"""Does a domain imitate a brand? Edit distance, homoglyphs, punycode, and brand-plus-words."""
import functools
import re
import unicodedata

from rapidfuzz.distance import DamerauLevenshtein

from . import refs
from .context import domain_label, registrable

BRAND_NAMES = sorted({b.replace(" ", "") for b in refs.BRANDS}, key=len, reverse=True)
BRAND_TO_DOMAINS = {b.replace(" ", ""): set(d) for b, d in refs.BRANDS.items()}

# Characters that read as another: digits and Latin pairs, then Cyrillic and Greek that look Latin.
_SKELETON = str.maketrans({
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g", "|": "l", "!": "i",
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ԁ": "d", "ѕ": "s",
    "ɡ": "g", "ӏ": "l", "ο": "o", "α": "a", "ν": "v", "τ": "t", "ρ": "p", "κ": "k", "ι": "i", "υ": "u",
})


def skeleton(label):
    s = unicodedata.normalize("NFKD", label.lower())
    s = "".join(c for c in s if not unicodedata.combining(c)).translate(_SKELETON)
    s = s.replace("rn", "m").replace("vv", "w").replace("cl", "d").replace("-", "")
    return s.replace("l", "i")


_BRAND_SKELETONS = {skeleton(b): b for b in BRAND_NAMES if len(b) >= 4}


@functools.lru_cache(maxsize=100_000)
def check(host):
    """-> (brand, kind, distance). kind is '' when the domain is the brand's own or imitates none.

    kinds: 'punycode' (IDN that decodes to a brand skeleton), 'homoglyph' (same skeleton, other spelling),
           'typo' (edit distance 1-2 from the brand), 'brand_plus' (brand name inside a longer label,
           e.g. paypal-secure-login), 'brand_subdomain' (paypal.com.evil.ru: brand appears left of the real domain).
    """
    host = (host or "").lower().strip(".")
    if not host:
        return "", "", 0
    reg = registrable(host)
    if reg in _OWN:
        return _OWN[reg], "", 0
    label = domain_label(host)
    decoded = label
    if label.startswith("xn--"):
        try:
            decoded = label.encode("ascii").decode("idna")
        except UnicodeError:
            decoded = label
    sk = skeleton(decoded)
    if sk in _BRAND_SKELETONS:
        brand = _BRAND_SKELETONS[sk]
        if decoded != label:
            return brand, "punycode", 0
        if label != brand:
            return brand, "homoglyph", 0
        return brand, "brand_other_suffix", 0   # paypal.ru, paypal.co.ng.xyz: brand label on a domain it doesn't own
    for brand in BRAND_NAMES:
        if len(brand) >= 5 and len(sk) > len(skeleton(brand)) and skeleton(brand) in sk:
            return brand, "brand_plus", 0
    if len(label) >= 4:
        for brand in BRAND_NAMES:
            if len(brand) < 5 or abs(len(brand) - len(label)) > 2:
                continue
            d = DamerauLevenshtein.distance(label, brand, score_cutoff=2)
            if 0 < d <= (1 if len(brand) < 7 else 2):
                return brand, "typo", d
    left = host[: -len(reg)] if host.endswith(reg) else ""
    for brand in BRAND_NAMES:
        if len(brand) >= 4 and re.search(rf"(?:^|[.\-]){re.escape(brand)}(?:[.\-]|$)", left):
            return brand, "brand_subdomain", 0
    return "", "", 0


_OWN = {}
for _b, _ds in BRAND_TO_DOMAINS.items():
    for _d in _ds:
        _OWN.setdefault(registrable(_d), _b)


def brands_named(text):
    """Brands a display name or subject names in words ('PayPal Service', 'Wells Fargo Online')."""
    t = re.sub(r"[^a-z0-9]", "", (text or "").lower())
    if not t:
        return []
    return [b for b in BRAND_NAMES if len(b) >= 4 and b in t] or [b for b in BRAND_NAMES if len(b) == 3 and re.search(rf"\b{b}\b", (text or "").lower())]


def owns(brand, host):
    return registrable(host) in {registrable(d) for d in BRAND_TO_DOMAINS.get(brand, ())}
