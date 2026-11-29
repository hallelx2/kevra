"""One raw message -> one row with every feature group, presence flags and provenance.

The same function handles every source. Table-form datasets (sender, subject, body columns) are
first rebuilt as a minimal message by `from_fields`, so they go through this exact code too, and
their presence flags say which groups they lack.
"""
import hashlib
import re
from datetime import datetime, timezone
from email import message_from_bytes
from email.message import Message
from email.policy import compat32

from charset_normalizer import from_bytes as cn_from_bytes

from . import headers as H
from . import lookalike, refs, text as T
from .attachments import attachments
from .context import is_ip, registrable

BODY_KEEP = 64_000            # characters of body text kept per row (the prompt cuts further)
SA_WRAPPER_RE = re.compile(r"Spam detection software, running on the system|This is a multi-part message in MIME format.*?SpamAssassin", re.S)
HOST_RE = re.compile(r"(?<![\w@.-])((?:[a-z0-9-]{1,63}\.)+[a-z]{2,24})(?![\w-])", re.I)
YEAR_MIN, YEAR_MAX = 1995, 2026


def parse_bytes(raw: bytes) -> Message:
    return message_from_bytes(raw, policy=compat32)


def unwrap_filter_report(msg):
    """SpamAssassin's report_safe wraps a spam in a report and attaches the original. Use the original."""
    if not msg.is_multipart():
        return msg, False
    first = next((p for p in msg.walk() if p.get_content_type() == "text/plain"), None)
    if first is None:
        return msg, False
    txt = _decode_part(first)[0]
    if not SA_WRAPPER_RE.search(txt[:3000]):
        return msg, False
    for p in msg.walk():
        if p.get_content_type() == "message/rfc822":
            inner = p.get_payload()
            if isinstance(inner, list) and inner:
                return inner[0], True
    return msg, False


def strip_verdicts(msg):
    removed = sorted({k.lower() for k in msg.keys() if H.is_verdict_header(k)})
    for k in removed:
        del msg[k]
    return removed


def _decode_part(part):
    """-> (text, charset_used, had_error)"""
    try:
        data = part.get_payload(decode=True)
    except Exception:
        data = None
    if data is None:
        payload = part.get_payload()
        return (payload if isinstance(payload, str) else ""), "", False
    cs = (part.get_content_charset() or "").lower()
    if cs in ("", "us-ascii", "ascii", "unknown-8bit", "x-unknown", "default", "_charset_"):
        try:
            return data.decode("utf-8"), cs or "utf-8", False
        except UnicodeDecodeError:
            guess = cn_from_bytes(data[:200_000]).best()
            if guess is not None:
                return str(guess), guess.encoding, cs not in ("",)
            return data.decode("latin-1"), "latin-1", True
    try:
        return data.decode(cs), cs, False
    except (LookupError, UnicodeDecodeError):
        try:
            return data.decode(cs, errors="replace"), cs, True
        except LookupError:
            return data.decode("utf-8", errors="replace"), "utf-8", True


def body_parts(msg):
    plain, html, charsets, errors = [], [], set(), 0
    n_parts = 0
    for part in msg.walk():
        if part.is_multipart():
            continue
        n_parts += 1
        ctype = part.get_content_type()
        if (part.get_content_disposition() or "") == "attachment" or part.get_filename():
            continue
        if ctype in ("text/plain", "text/html"):
            txt, cs, err = _decode_part(part)
            charsets.add(cs)
            errors += int(err)
            (plain if ctype == "text/plain" else html).append(txt)
    return plain, html, sorted(c for c in charsets if c), errors, n_parts


def build_row(msg: Message, ctx, *, source, source_id, label_original="", label_family="",
              sent_at=None, extra=None, raw_size=None, structured=True):
    """structured=False marks a row rebuilt from table columns: no MIME, no path, no bulk headers."""
    errors = []
    msg, unwrapped = unwrap_filter_report(msg)
    stripped = strip_verdicts(msg)

    try:
        who = H.who(msg, ctx)
    except Exception as e:  # noqa: BLE001 - malformed headers must not drop the row
        errors.append(f"who:{type(e).__name__}")
        who = {}
    try:
        path = H.path(msg, ctx)
    except Exception as e:  # noqa: BLE001
        errors.append(f"path:{type(e).__name__}")
        path = {}
    try:
        bulk = H.bulk(msg, ctx)
    except Exception as e:  # noqa: BLE001
        errors.append(f"bulk:{type(e).__name__}")
        bulk = {}
    try:
        att = attachments(msg)
    except Exception as e:  # noqa: BLE001
        errors.append(f"att:{type(e).__name__}")
        att = {}

    plain, html, charsets, cs_errors, n_parts = body_parts(msg)
    hf = None
    if html:
        try:
            hf = T.html_facts("\n".join(html))
        except Exception as e:  # noqa: BLE001
            errors.append(f"html:{type(e).__name__}")
    plain_text = T.tidy("\n\n".join(plain))
    html_text = hf["text"] if hf else ""
    body = plain_text if len(plain_text) >= 20 or not html_text else html_text
    subject_raw = H.decode(msg.get("Subject")).strip()

    # ---- links ---------------------------------------------------------------------------
    anchor_links = hf["links"] if hf else []
    text_links = [(u, "") for u in T.text_urls(plain_text or html_text)]
    seen, links = set(), []
    for href, shown in anchor_links + text_links:
        key = (href, shown)
        if key not in seen:
            seen.add(key)
            links.append((href, shown))
    from_reg = who.get("_from_registrable", "")
    hosts, schemes = [], []
    text_target_mismatch = shortened = ip_links = odd_ports = lookalikes = mailto = tel = data_js = 0
    link_brands, at_in_url, idn = set(), 0, 0
    for href, shown in links:
        host, parts, scheme = T.url_host(href)
        schemes.append(scheme)
        if scheme == "mailto":
            mailto += 1
            continue
        if scheme == "tel":
            tel += 1
            continue
        if scheme in ("javascript", "data", "vbscript"):
            data_js += 1
            continue
        if not host:
            continue
        hosts.append(host)
        reg = registrable(host)
        if is_ip(host):
            ip_links += 1
        if reg in refs.SHORTENERS:
            shortened += 1
        if parts is not None and T._safe_port(parts) not in (None, 80, 443):
            odd_ports += 1
        if parts is not None and "@" in (parts.netloc or ""):
            at_in_url += 1
        if "xn--" in host:
            idn += 1
        b, kind, _ = lookalike.check(host)
        if kind:
            lookalikes += 1
            link_brands.add(b)
        shown_dom = T.displayed_domain(shown)
        if shown_dom and registrable(shown_dom) != reg:
            text_target_mismatch += 1
    regs = [registrable(h) for h in hosts]
    distinct = sorted(set(regs))
    ranks = [ctx.rank(r) for r in distinct]

    links_f = {
        "links_present": bool(links),
        "links_count": len(links),
        "links_distinct_domains": len(distinct),
        "links_domains": [ctx.pseudo_domain(r) for r in distinct][:50],
        "links_text_target_mismatch": text_target_mismatch,
        "links_shortened": shortened,
        "links_ip_literal": ip_links,
        "links_odd_port": odd_ports,
        "links_userinfo_at": at_in_url,
        "links_punycode": idn,
        "links_lookalike": lookalikes,
        "links_lookalike_brands": sorted(link_brands),
        "links_http_only": sum(1 for s in schemes if s == "http"),
        "links_mailto": mailto,
        "links_tel": tel,
        "links_script_or_data": data_js,
        "links_unranked_domains": sum(1 for r in ranks if r == 0),
        "links_min_rank": min([r for r in ranks if r] or [0]),
        "links_to_sender_domain": sum(1 for r in regs if from_reg and r == from_reg),
        "links_off_sender_domain": sum(1 for r in regs if from_reg and r != from_reg),
    }

    # ---- form ----------------------------------------------------------------------------
    ctype_top = msg.get_content_type()
    style = T.style_stats(body)
    subj_style = T.style_stats(subject_raw)
    lang, lang_p = ctx.language(body or subject_raw)
    form = {
        "form_content_type": ctype_top,
        "form_parts": n_parts,
        "form_has_plain": bool(plain_text),
        "form_has_html": bool(html),
        "form_html_only": bool(html) and not plain_text,
        "form_charsets": charsets,
        "form_charset_errors": cs_errors,
        "form_html_chars": sum(len(h) for h in html),
        "form_html_text_ratio": (len(html_text) / max(1, sum(len(h) for h in html))) if html else 0.0,
        "form_plain_html_disagree": bool(plain_text and html_text) and _disagree(plain_text, html_text),
        "form_hidden_chars": hf["hidden_chars"] if hf else 0,
        "form_tiny_font_chars": hf["tiny_font_chars"] if hf else 0,
        "form_white_text_chars": hf["white_text_chars"] if hf else 0,
        "form_hidden_blocks": hf["hidden_blocks"] if hf else 0,
        "form_hidden_preheader": hf["hidden_preheader"] if hf else False,
        "form_hidden_chars_other": hf["hidden_chars_other"] if hf else 0,
        "form_images": hf["img_count"] if hf else 0,
        "form_remote_images": hf["img_remote"] if hf else 0,
        "form_tracking_pixels": hf["tracking_pixels"] if hf else 0,
        "form_data_uri_images": hf["img_data_uri"] if hf else 0,
        "form_image_only": bool(hf and hf["img_count"] and len(html_text) < 200),
        "form_html_forms": hf["forms"] if hf else 0,
        "form_password_inputs": hf["password_inputs"] if hf else 0,
        "form_scripts": hf["scripts"] if hf else 0,
        "form_iframes": hf["iframes"] if hf else 0,
        "form_meta_refresh": hf["meta_refresh"] if hf else 0,
        "form_body_chars": style["chars"],
        "form_body_words": style["words"],
        "form_upper_ratio": style["upper_ratio"],
        "form_non_ascii_ratio": style["non_ascii_ratio"],
        "form_exclamations": style["exclamations"],
        "form_currency_marks": style["currency_marks"],
        "form_mixed_script_words": style["mixed_script_words"],
        "form_scripts_used": style["scripts"],
        "form_zero_width_chars": len(T.ZERO_WIDTH_RE.findall(body)) + len(T.ZERO_WIDTH_RE.findall(subject_raw)),
        "form_quoted_ratio": T.quoted_ratio(body),
        "form_language": lang,
        "form_language_p": lang_p,
        "form_subject_chars": len(subject_raw),
        "form_subject_upper_ratio": subj_style["upper_ratio"],
        "form_subject_reply": bool(re.match(r"^\s*(re|aw|sv|antw)\s*:", subject_raw, re.I)),
        "form_subject_forward": bool(re.match(r"^\s*(fwd?|wg|tr)\s*:", subject_raw, re.I)),
        "form_subject_encoded": "=?" in str(msg.get("Subject") or ""),
        "form_subject_mixed_script": subj_style["mixed_script_words"],
    }

    # ---- message text, scrubbed the same way for every source ---------------------------
    own = set()
    for n in who.get("_to_names", []):
        own |= {w for w in re.split(r"[^\w'-]+", n) if len(w) >= 3}
    for a in who.get("_to_addrs", []):
        local = a.partition("@")[0]
        own |= {w for w in re.split(r"[._+\-\d]+", local) if len(w) >= 3}
    own -= {"the", "and", "info", "admin", "support", "team", "sales", "mail", "contact", "office", "user", "undisclosed", "recipients"}
    scrub = lambda s: T.scrub_text(s, ctx, sorted(own, key=len, reverse=True))  # noqa: E731
    body_scrubbed = scrub(body[: BODY_KEEP * 2])[:BODY_KEEP]
    subject_scrubbed = scrub(subject_raw)[:1000]

    try:
        heldback = H.auth(msg, ctx, lambda s: scrub_hosts(scrub(s), ctx))
    except Exception as e:  # noqa: BLE001
        errors.append(f"auth:{type(e).__name__}")
        heldback = {}

    # ---- when ----------------------------------------------------------------------------
    when = sent_at or path.get("_first_hop") or path.get("_date_header")
    if when is not None and when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    if when is not None and not (YEAR_MIN <= when.year <= YEAR_MAX):
        when = None

    norm = re.sub(r"\W+", " ", (subject_scrubbed + " " + body_scrubbed).lower()).strip()
    row = {
        "row_id": f"{source}:{source_id}",
        "prov_source": source,
        "prov_source_id": str(source_id),
        "prov_label_original": str(label_original),
        "prov_label_family": label_family,
        "prov_sent_at": when.astimezone(timezone.utc) if when else None,
        "prov_year": when.year if when else 0,
        "prov_hour_utc": when.astimezone(timezone.utc).hour if when else -1,
        "prov_weekday": when.weekday() if when else -1,
        "prov_raw_bytes": raw_size or 0,
        "prov_content_sha256": hashlib.sha256(norm.encode()).hexdigest(),
        "prov_stripped_headers": stripped,
        "prov_unwrapped_filter_report": unwrapped,
        "prov_structured": structured,
        "prov_parse_errors": errors,
        "msg_subject": subject_scrubbed,
        "msg_body": body_scrubbed,
        "msg_body_truncated": len(body) > BODY_KEEP,
    }
    for part in (who, path, bulk, att, links_f, form, heldback):
        row.update({k: v for k, v in part.items() if not k.startswith("_")})

    row.update({
        "present_who": bool(who.get("who_from_present")),
        "present_who_full": structured and bool(who.get("who_from_present")),
        "present_path": structured and bool(path.get("path_present")),
        "present_links": True,
        "present_attachments": structured,
        "present_form": structured,
        "present_bulk": structured,
        "present_auth": structured and bool(heldback.get("heldback_auth_results_raw") or heldback.get("heldback_auth_received_spf")),
        "present_message": bool(body_scrubbed or subject_scrubbed),
        "present_date": when is not None,
        "present_recipient": False,
    })
    if not structured:
        # table rows: these groups were never observed, so their values must not read as "absent signal"
        for k in list(row):
            if k.startswith(("path_", "att_", "bulk_")) and isinstance(row[k], bool):
                row[k] = False
        if not msg.get("To"):
            row["who_undisclosed_recipients"] = False
    if extra:
        row.update(extra)
    return row


def _disagree(plain, html_text):
    a = set(re.findall(r"\w{4,}", plain.lower()))
    b = set(re.findall(r"\w{4,}", html_text.lower()))
    if not a or not b:
        return False
    return len(a & b) / len(a | b) < 0.2


def scrub_hosts(s, ctx):
    """Hide host names that are not public (used on raw header text)."""
    return HOST_RE.sub(lambda m: ctx.pseudo_domain(m.group(1)) if "." in m.group(1) else m.group(1), s)


# ---- table-form sources -------------------------------------------------------------------
HTMLISH = re.compile(r"<\s*(html|body|div|table|p|a\s+href|br|font|span)\b", re.I)


def from_fields(*, sender="", receiver="", date=None, subject="", body=""):
    """Rebuild a minimal message from dataset columns, so it can go through build_row."""
    m = Message()
    if sender:
        m["From"] = _clean_header(sender)
    if receiver:
        m["To"] = _clean_header(receiver)
    if subject:
        m["Subject"] = _clean_header(subject)
    body = (body or "").encode("utf-8", "replace").decode("utf-8")
    m.set_payload(body, charset="utf-8")
    if HTMLISH.search(body[:5000]):
        m.set_type("text/html")
    return m, _to_dt(date)


def _clean_header(v):
    return " ".join(str(v).replace("\r", " ").replace("\n", " ").split())[:2000]


def _to_dt(d):
    if d is None or d == "" or (isinstance(d, float) and d != d):
        return None
    if isinstance(d, datetime):
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    try:
        import pandas as pd
        ts = pd.Timestamp(d)
        if pd.isna(ts):
            return None
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return ts.to_pydatetime()
    except Exception:
        return H._date(str(d))
