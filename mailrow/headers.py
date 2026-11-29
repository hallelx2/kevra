"""Header feature groups: who, path, bulk, and the held-back authentication results."""
import ipaddress
import re
from datetime import timezone
from email.header import decode_header, make_header
from email.utils import getaddresses, parseaddr, parsedate_to_datetime

from . import lookalike, refs
from .context import is_ip, registrable


def decode(value):
    """RFC 2047 header -> text, never raising."""
    if value is None:
        return ""
    value = str(value)
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def addr_domain(addr):
    addr = (addr or "").strip().strip("<>").lower()
    return addr.rpartition("@")[2].strip(".") if "@" in addr else ""


def is_verdict_header(name):
    n = name.lower()
    return n.startswith(refs.VERDICT_HEADER_PREFIXES) or n in refs.MAILBOX_STATE_HEADERS


# ---- who ------------------------------------------------------------------------------------
def who(msg, ctx):
    from_raw = decode(msg.get("From"))
    name, addr = parseaddr(from_raw)
    addr = addr.lower()
    fdom = addr_domain(addr)
    rp = addr_domain(parseaddr(decode(msg.get("Return-Path")))[1])
    sender = addr_domain(parseaddr(decode(msg.get("Sender")))[1])
    reply_addrs = [a.lower() for _, a in getaddresses([decode(v) for v in msg.get_all("Reply-To", [])]) if a]
    reply_doms = [addr_domain(a) for a in reply_addrs]
    mid = decode(msg.get("Message-ID")).strip()
    mid_dom = mid.strip("<>").rpartition("@")[2].strip(">").lower() if "@" in mid else ""
    to = getaddresses([decode(v) for v in msg.get_all("To", [])])
    cc = getaddresses([decode(v) for v in msg.get_all("Cc", [])])

    def same(a, b):
        return bool(a and b) and registrable(a) == registrable(b)

    named = lookalike.brands_named(name)
    brand_mismatch = bool(named) and not any(lookalike.owns(b, fdom) for b in named)
    la_brand, la_kind, la_dist = lookalike.check(fdom)
    name_addr = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", name or "")
    rp_brand, rp_kind, _ = lookalike.check(rp)
    return {
        "who_from_present": bool(addr),
        "who_from_address": ctx.pseudo_address(addr) if addr else "",
        "who_from_domain": ctx.pseudo_domain(fdom),
        "who_from_domain_rank": ctx.rank(fdom) if fdom else 0,
        "who_from_freemail": registrable(fdom) in refs.FREEMAIL,
        "who_from_is_ip_literal": bool(fdom) and is_ip(fdom.strip("[]")),
        "who_from_local_digits": sum(c.isdigit() for c in addr.partition("@")[0]),
        "who_from_local_len": len(addr.partition("@")[0]),
        "who_display_name_present": bool(name.strip()),
        "who_display_brands": named,
        "who_display_brand_not_sender": brand_mismatch,
        "who_display_has_other_address": bool(name_addr) and name_addr.group(0).lower() != addr,
        "who_freemail_claims_brand": registrable(fdom) in refs.FREEMAIL and bool(named),
        "who_lookalike_brand": la_brand if la_kind else "",
        "who_lookalike_kind": la_kind,
        "who_lookalike_distance": la_dist,
        "who_return_path_present": bool(rp),
        "who_return_path_differs": bool(rp and fdom) and not same(rp, fdom),
        "who_return_path_lookalike": rp_kind,
        "who_sender_header_differs": bool(sender and fdom) and not same(sender, fdom),
        "who_reply_to_present": bool(reply_addrs),
        "who_reply_to_differs": any(not same(d, fdom) for d in reply_doms) if reply_doms and fdom else False,
        "who_reply_to_freemail": any(registrable(d) in refs.FREEMAIL for d in reply_doms),
        "who_message_id_present": bool(mid),
        "who_message_id_differs": bool(mid_dom and fdom) and not same(mid_dom, fdom),
        "who_to_count": len([a for _, a in to if a]),
        "who_cc_count": len([a for _, a in cc if a]),
        "who_undisclosed_recipients": "undisclosed" in decode(msg.get("To")).lower() or (not to and not cc),
        "who_to_addresses": [ctx.pseudo_address(a.lower()) for _, a in to + cc if a][:50],
        # raw values kept for the recipient post-pass and dedup, hashed
        "_from_registrable": registrable(fdom),
        "_to_names": [n for n, _ in to + cc if n],
        "_to_addrs": [a.lower() for _, a in to + cc if a],
    }


# ---- path -----------------------------------------------------------------------------------
RCV_FROM_RE = re.compile(r"\bfrom\s+(\S+)(.*?)(?=\bby\b|\bwith\b|\bid\b|;|$)", re.I | re.S)
RCV_BY_RE = re.compile(r"\bby\s+(\S+)", re.I)
RCV_IP_RE = re.compile(r"\[(?:IPv6:)?([0-9a-f:.]+)\]|\((?:[^()]*?\s)?\[?((?:\d{1,3}\.){3}\d{1,3})\]?\)", re.I)


def _date(value):
    try:
        d = parsedate_to_datetime(value.strip())
        if d is None:
            return None
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d
    except Exception:
        return None


def _public(ip):
    try:
        a = ipaddress.ip_address(ip)
        return a.is_global
    except ValueError:
        return False


def parse_received(line):
    line = " ".join(decode(line).split())
    head, _, when = line.rpartition(";")
    if not head:
        head, when = line, ""
    m = RCV_FROM_RE.search(head)
    frm_host, ip = "", ""
    if m:
        frm_host = m.group(1).strip("()[]").lower()
        for a, b in RCV_IP_RE.findall(m.group(2) or ""):
            cand = a or b
            if cand and is_ip(cand):
                ip = cand
                break
        if not ip and is_ip(frm_host):
            ip = frm_host
    by = RCV_BY_RE.search(head)
    return {"from_host": frm_host, "ip": ip, "by_host": by.group(1).strip("()[];").lower() if by else "", "date": _date(when)}


def path(msg, ctx, sent_at=None):
    hops = [parse_received(v) for v in msg.get_all("Received", [])]   # top = newest
    chain = list(reversed(hops))                                       # oldest first
    origin = next((h for h in chain if h["ip"] and _public(h["ip"])), None)
    dates = [h["date"] for h in chain if h["date"]]
    out_of_order = sum(1 for a, b in zip(dates, dates[1:]) if (b - a).total_seconds() < -300)
    span = (dates[-1] - dates[0]).total_seconds() if len(dates) >= 2 else 0.0
    date_hdr = _date(decode(msg.get("Date")))
    tz_min = int(date_hdr.utcoffset().total_seconds() // 60) if date_hdr and date_hdr.utcoffset() is not None else None
    first_seen = dates[0] if dates else None
    claimed_vs_first = (first_seen - date_hdr).total_seconds() if (first_seen and date_hdr) else None
    geo = ctx.geo(origin["ip"]) if origin else ctx.geo("")
    helo_mismatch = False
    if origin and origin["from_host"] and not is_ip(origin["from_host"]):
        helo_mismatch = "." not in origin["from_host"]
    return {
        "path_present": bool(hops),
        "path_hops": len(hops),
        "path_origin_ip": ctx.pseudo_ip(origin["ip"]) if origin else "",
        "path_origin_ipv6": bool(origin) and ":" in origin["ip"],
        "path_origin_country": geo["country"],
        "path_origin_asn": geo["asn"],
        "path_origin_asn_org": geo["asn_org"],
        "path_origin_helo_domain": ctx.pseudo_domain(origin["from_host"]) if origin and origin["from_host"] and not is_ip(origin["from_host"]) else "",
        "path_origin_helo_bare": helo_mismatch,
        "path_private_hops": sum(1 for h in chain if h["ip"] and not _public(h["ip"])),
        "path_dated_hops": len(dates),
        "path_out_of_order": out_of_order,
        "path_transit_seconds": span,
        "path_date_present": date_hdr is not None,
        "path_date_tz_minutes": tz_min if tz_min is not None else -9999,
        "path_date_vs_first_hop_seconds": claimed_vs_first if claimed_vs_first is not None else 0.0,
        "path_date_in_future": bool(date_hdr and first_seen and (date_hdr - first_seen).total_seconds() > 86400),
        "_date_header": date_hdr,
        "_first_hop": first_seen,
    }


# ---- bulk -----------------------------------------------------------------------------------
def bulk(msg, ctx, rp_domain=""):
    names = {k.lower() for k in msg.keys()}
    esp = set()
    for h, which in refs.ESP_HEADERS.items():
        if h in names and which:
            esp.add(which)
    if "feedback-id" in names:
        fid = decode(msg.get("Feedback-ID")).lower()
        esp.add("google_postmaster_feedback_id")
        for which in set(refs.ESP_DOMAINS.values()) | {v for v in refs.ESP_HEADERS.values() if v}:
            token = which.split("_")[0]
            if len(token) >= 4 and token not in ("generic", "google") and token in fid:
                esp.add(which)
    hosts = [addr_domain(parseaddr(decode(msg.get("Return-Path")))[1])]
    hosts += [parse_received(v)["from_host"] for v in msg.get_all("Received", [])[:6]]
    for host in hosts:
        reg = registrable(host)
        if reg in refs.ESP_DOMAINS:
            esp.add(refs.ESP_DOMAINS[reg])
    prec = decode(msg.get("Precedence")).strip().lower()
    lu = decode(msg.get("List-Unsubscribe"))
    mailer = decode(msg.get("X-Mailer") or msg.get("User-Agent")).strip()
    return {
        "bulk_list_unsubscribe": bool(lu),
        "bulk_list_unsubscribe_mailto": "mailto:" in lu.lower(),
        "bulk_list_unsubscribe_one_click": "one-click" in decode(msg.get("List-Unsubscribe-Post")).lower(),
        "bulk_list_id": bool(msg.get("List-Id")),
        "bulk_list_other": bool(names & {"list-post", "list-help", "list-subscribe", "list-archive", "list-owner"}),
        "bulk_precedence": prec if prec in ("bulk", "list", "junk", "auto_reply", "first-class") else ("other" if prec else ""),
        "bulk_auto_submitted": decode(msg.get("Auto-Submitted")).strip().lower()[:20],
        "bulk_esp": sorted(esp),
        "bulk_feedback_id": "feedback-id" in names,
        "bulk_mailer": mailer_family(mailer),
    }


MAILER_FAMILIES = [
    ("outlook", r"outlook|microsoft (?:office|cdo|mapi)"), ("apple_mail", r"apple mail|iphone mail|ipad mail"),
    ("thunderbird", r"thunderbird|mozilla"), ("gmail_app", r"gmail"), ("phpmailer", r"phpmailer"),
    ("php", r"\bphp\b"), ("swiftmailer", r"swift ?mailer"), ("mutt", r"\bmutt\b"), ("pine", r"\b(?:al)?pine\b"),
    ("eudora", r"eudora"), ("lotus", r"lotus|notes"), ("evolution", r"evolution"), ("kmail", r"kmail"),
    ("sendblaster", r"sendblaster|atomic mail|mailking|group mail|massmail|bulk"), ("python", r"python"),
    ("java", r"javamail"), ("roundcube", r"roundcube"), ("squirrelmail", r"squirrelmail"), ("yahoo", r"yahoo"),
    ("zimbra", r"zimbra"), ("mailchimp", r"mailchimp"), ("marketing_tool", r"campaign|newsletter|e-?marketing"),
]


def mailer_family(m):
    if not m:
        return ""
    low = m.lower()
    for fam, pat in MAILER_FAMILIES:
        if re.search(pat, low):
            return fam
    return "other"


# ---- authentication, held back (stored, not used as a feature for now) ------------------------
AR_RE = {k: re.compile(rf"\b{k}\s*=\s*(\w+)", re.I) for k in ("spf", "dkim", "dmarc", "arc", "compauth")}


def auth(msg, ctx, scrub):
    ar = msg.get_all("Authentication-Results", []) or []
    top = decode(ar[0]) if ar else ""
    out = {f"heldback_auth_{k}": (r.search(top).group(1).lower() if r.search(top) else "") for k, r in AR_RE.items()}
    spf = decode((msg.get_all("Received-SPF") or [""])[0])
    out["heldback_auth_received_spf"] = spf.split()[0].lower() if spf.strip() else ""
    out["heldback_auth_dkim_signatures"] = len(msg.get_all("DKIM-Signature", []) or [])
    out["heldback_auth_arc_sets"] = len(msg.get_all("ARC-Seal", []) or [])
    dkim_d = [m.group(1).lower() for v in (msg.get_all("DKIM-Signature", []) or [])
              for m in [re.search(r"\bd=([^;\s]+)", decode(v))] if m]
    out["heldback_auth_dkim_domains"] = [ctx.pseudo_domain(d) for d in dkim_d]
    out["heldback_auth_results_raw"] = scrub(" | ".join(decode(v) for v in ar))[:2000]
    return out
