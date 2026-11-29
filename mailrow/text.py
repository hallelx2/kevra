"""Body text: HTML to text, hidden text, links, and the scrubbing that runs on every source alike.

Scrubbing is the same for public and private mail, so the text style never gives the source away:
addresses and IPs become tokens, URLs keep their domain (hashed unless public) and the readable
words of their path, and long ids, query values and the recipient's own name are removed.
"""
import re
import unicodedata
from urllib.parse import urlsplit, unquote

from selectolax.lexbor import LexborHTMLParser as HTMLParser

from .context import is_ip, registrable

# ASCII-only on both sides, so "(-name@x.com-)", "mailto:a@b.com" and addresses inside CJK text are all caught
# local parts run past RFC 5321's 64 characters in real mail (list reply tokens), so no cap here
EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+'])[A-Za-z0-9._%+'=-]{1,512}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24}(?![A-Za-z0-9])")
IPV4_RE = re.compile(r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\d.])")
URL_RE = re.compile(
    r"""(?:(?:https?|ftp)://|www\.)[^\s<>"'`{}|\\^\[\]]+""", re.I)
BARE_DOMAIN_URL_RE = re.compile(r"(?<![@\w.-])(?:[a-z0-9-]+\.)+(?:com|net|org|info|biz|ru|cn|io|co|xyz|top|online|site|ng|uk|de)/[^\s<>\"']*", re.I)
ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿­]")
LONG_ID_RE = re.compile(r"^(?=.*\d)[A-Za-z0-9_\-=%.]{12,}$|^[0-9a-f]{8,}$|^\d{4,}$", re.I)
WS_RE = re.compile(r"[ \t\r\f\v]+")
NL_RE = re.compile(r"\n\s*\n\s*\n+")

HIDDEN_STYLE_RE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)|max-height\s*:\s*0|"
    r"height\s*:\s*0(?:px)?\s*;.*overflow\s*:\s*hidden", re.I)
TINY_STYLE_RE = re.compile(r"font-size\s*:\s*[01](?:\.\d+)?(?:px|pt)?\s*(?:;|$)", re.I)
WHITE_STYLE_RE = re.compile(r"(?<![-\w])color\s*:\s*(?:#fff(?:fff)?|white|rgb\(\s*255\s*,\s*255\s*,\s*255\s*\))\s*(?:;|$)", re.I)
PREHEADER_MAX = 250   # marketing mail hides one short preview line: a known pattern, counted apart


# ---- HTML -----------------------------------------------------------------------------------
def html_facts(html):
    """Text, links, images and the tricks hidden in an HTML body."""
    tree = HTMLParser(html)
    out = {"links": [], "img_count": 0, "img_remote": 0, "tracking_pixels": 0, "img_data_uri": 0,
           "forms": 0, "password_inputs": 0, "scripts": 0, "iframes": 0, "hidden_chars": 0, "tiny_font_chars": 0,
           "white_text_chars": 0, "hidden_blocks": 0, "hidden_preheader": False, "hidden_chars_other": 0,
           "meta_refresh": 0, "base_tag": 0}
    blocks = []
    for node in tree.css("[style]"):
        style = node.attributes.get("style") or ""
        n = len((node.text(deep=True, separator=" ") or "").strip())
        if HIDDEN_STYLE_RE.search(style):
            if n:
                blocks.append(n)
        elif TINY_STYLE_RE.search(style):
            out["tiny_font_chars"] += n
        elif WHITE_STYLE_RE.search(style):
            out["white_text_chars"] += n
    out["hidden_blocks"] = len(blocks)
    out["hidden_chars"] = sum(blocks)
    if blocks and blocks[0] <= PREHEADER_MAX:
        out["hidden_preheader"] = True
        out["hidden_chars_other"] = sum(blocks[1:])
    else:
        out["hidden_chars_other"] = sum(blocks)
    for node in tree.css("font[size]"):
        if (node.attributes.get("size") or "").strip() in ("0", "1", "-2", "-3"):
            out["tiny_font_chars"] += len((node.text(deep=True) or "").strip())
    for a in tree.css("a[href], area[href]"):
        href = (a.attributes.get("href") or "").strip()
        if href:
            out["links"].append((href, (a.text(deep=True, separator=" ") or "").strip()[:300]))
    for img in tree.css("img"):
        out["img_count"] += 1
        src = (img.attributes.get("src") or "").strip().lower()
        if src.startswith(("http://", "https://", "//")):
            out["img_remote"] += 1
        if src.startswith("data:"):
            out["img_data_uri"] += 1
        w, hgt = (img.attributes.get("width") or "").strip(), (img.attributes.get("height") or "").strip()
        if w in ("0", "1", "1px") and hgt in ("0", "1", "1px"):
            out["tracking_pixels"] += 1
    out["forms"] = len(tree.css("form"))
    out["password_inputs"] = len(tree.css("input[type=password]"))
    out["scripts"] = len(tree.css("script"))
    out["iframes"] = len(tree.css("iframe, frame, object, embed"))
    out["meta_refresh"] = sum(1 for m in tree.css("meta[http-equiv]")
                              if (m.attributes.get("http-equiv") or "").lower() == "refresh")
    out["base_tag"] = len(tree.css("base[href]"))
    for tag in tree.css("script, style, head, noscript, title"):
        tag.decompose()
    body = tree.body or tree.root
    text = body.text(deep=True, separator="\n") if body else ""
    out["text"] = tidy(text)
    return out


def tidy(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(WS_RE.sub(" ", line).strip() for line in text.split("\n"))
    return NL_RE.sub("\n\n", text).strip()


# ---- links ----------------------------------------------------------------------------------
def text_urls(text):
    urls = [m.group(0).rstrip(".,;:!?)]}'\"") for m in URL_RE.finditer(text or "")]
    urls += [m.group(0).rstrip(".,;:!?)]}'\"") for m in BARE_DOMAIN_URL_RE.finditer(text or "")]
    return urls


def url_host(url):
    """Host of a URL, '' when there isn't one (mailto:, tel:, anchors)."""
    u = url.strip()
    if u.lower().startswith("www."):
        u = "http://" + u
    if u.startswith("//"):
        u = "http:" + u
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, re.I):
        if re.match(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}/", u, re.I):
            u = "http://" + u
        else:
            return "", None, u.split(":", 1)[0].lower() if ":" in u[:12] else ""
    try:
        parts = urlsplit(u)
        host = (parts.hostname or "").lower()
        return host, parts, parts.scheme.lower()
    except ValueError:
        return "", None, ""


DOMAINISH_RE = re.compile(r"(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,24})\b", re.I)


def displayed_domain(anchor_text):
    """A domain the link text shows the reader, if any ('www.paypal.com', 'https://bank.com/login')."""
    m = DOMAINISH_RE.search(anchor_text or "")
    if not m:
        return ""
    host = m.group(1).lower()
    return host if "." in host and not host.replace(".", "").isdigit() else ""


# ---- scrubbing ------------------------------------------------------------------------------
def scrub_url(url, ctx):
    host, parts, scheme = url_host(url)
    if not host:
        return "<link>"
    words = []
    if parts is not None:
        for seg in unquote(parts.path or "").split("/"):
            for piece in re.split(r"[._\-+]", seg):
                if piece and not LONG_ID_RE.match(piece) and piece.isalpha() and len(piece) <= 24:
                    words.append(piece.lower())
        if parts.query:
            keys = [kv.split("=", 1)[0] for kv in parts.query.split("&") if kv]
            words += [f"?{k.lower()}" for k in keys[:4] if k.isalpha() and len(k) <= 16]
    dom = ctx.pseudo_domain(host) if not is_ip(host) else ctx.pseudo_ip(host)
    port = f":{parts.port}" if parts is not None and _safe_port(parts) not in (None, 80, 443) else ""
    path = "/" + "/".join(words[:8]) if words else ""
    return f"<link {dom}{port}{path}>"


def _safe_port(parts):
    try:
        return parts.port
    except ValueError:
        return None


# an address glued to the next token by text flattening ("name@wsj.com1", "x@texas.net10/31/20"):
# only for endings common enough that the glued tail can't be part of the domain
GLUED_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+'])[A-Za-z0-9._%+'=-]{1,512}@(?:[A-Za-z0-9-]{1,63}\.)+"
    r"(?:com|net|org|edu|gov|mil|info|biz|co\.uk|org\.uk|ac\.uk|com\.au|co\.za|com\.ng|de|fr|ru|cn|jp|ca|uk|us|ng|in|br|it|es|nl)"
    r"(?=[0-9A-Z_]|[a-z]{1,3}\b)")
CID_RE = re.compile(r"\bcid:[^\s\]>)\"']+", re.I)


def scrub_text(text, ctx, own_names=()):
    """Apply the same privacy rewrite to any text: links, addresses, IPs, the recipient's own name."""
    if not text:
        return ""
    text = ZERO_WIDTH_RE.sub("", text)
    text = CID_RE.sub("<cid>", text)          # inline-image ids (image001.png@01D9...): not addresses, but they look like one
    text = URL_RE.sub(lambda m: scrub_url(m.group(0), ctx), text)
    text = BARE_DOMAIN_URL_RE.sub(lambda m: scrub_url(m.group(0), ctx), text)
    text = EMAIL_RE.sub(lambda m: "<email " + ctx.pseudo_address(m.group(0)) + ">", text)
    text = GLUED_EMAIL_RE.sub(lambda m: "<email " + ctx.pseudo_address(m.group(0)) + ">", text)
    text = IPV4_RE.sub(lambda m: "<" + ctx.pseudo_ip(m.group(0)) + ">", text)
    for name in own_names:
        if len(name) >= 3:
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "<recipient>", text, flags=re.I)
    return text


# ---- style measures -------------------------------------------------------------------------
def style_stats(text):
    letters = [c for c in text if c.isalpha()]
    n = len(letters) or 1
    words = text.split()
    scripts = set()
    mixed = 0
    for w in words[:3000]:
        ws = {_script(c) for c in w if c.isalpha()}
        ws.discard("other")
        if len(ws) > 1:
            mixed += 1
        scripts |= ws
    return {
        "chars": len(text),
        "words": len(words),
        "upper_ratio": sum(c.isupper() for c in letters) / n,
        "non_ascii_ratio": sum(ord(c) > 127 for c in text) / (len(text) or 1),
        "exclamations": text.count("!"),
        "currency_marks": len(re.findall(r"[$€£¥₦]|\b(?:usd|naira|gbp|eur)\b", text, re.I)),
        "mixed_script_words": mixed,
        "scripts": sorted(scripts),
    }


def _script(c):
    name = unicodedata.name(c, "")
    for s in ("LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "DEVANAGARI", "THAI"):
        if name.startswith(s) or (s == "CJK" and "CJK" in name):
            return s.lower()
    return "other"


QUOTE_LINE_RE = re.compile(r"^\s*>")
QUOTE_HEAD_RE = re.compile(r"^(?:On .{4,120} wrote:|-----\s*Original Message\s*-----|From: .+\nSent: )", re.M)


def quoted_ratio(text):
    lines = text.split("\n")
    if not lines:
        return 0.0
    q = sum(1 for line in lines if QUOTE_LINE_RE.match(line))
    m = QUOTE_HEAD_RE.search(text)
    tail = len(text) - m.start() if m else 0
    return max(q / len(lines), tail / (len(text) or 1))


def domain_of_registrable(host):
    return registrable(host)
