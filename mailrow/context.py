"""Everything the parser looks things up in, loaded once per worker process.

- the hashing key (a secret file on the data machine, never in the repo)
- Tranco top-1M domain popularity
- DB-IP lite country and network (ASN) databases
- fastText language identification (lid.176)
- the public suffix list, for registrable domains

Each lookup is optional: a missing file turns the feature off and records that it was off,
so tests can run without the large reference files.
"""
import csv
import functools
import hashlib
import hmac
import ipaddress
import os

import tldextract

from . import refs

REF_DIR = os.environ.get("MAILROW_REF", os.path.expanduser("~/data/ref"))
KEY_PATH = os.environ.get("MAILROW_KEY", os.path.expanduser("~/.gmailcreds/hash_key"))

# Offline: use the suffix list snapshot that ships with tldextract, never fetch.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


@functools.lru_cache(maxsize=200_000)
def registrable(host):
    """'mail.paypal.co.uk' -> 'paypal.co.uk'. IPs and junk come back lowercased as they are."""
    host = (host or "").strip().strip(".").lower()
    if not host:
        return ""
    try:
        host = host.encode("ascii").decode("idna") if host.startswith("xn--") or ".xn--" in host else host
    except UnicodeError:
        pass
    e = _extract(host)
    if e.domain and e.suffix:
        return f"{e.domain}.{e.suffix}"
    return host


@functools.lru_cache(maxsize=200_000)
def domain_label(host):
    """The registrable name without its suffix: 'paypal' for 'mail.paypal.co.uk'."""
    e = _extract((host or "").lower())
    return e.domain or (host or "").lower()


class Context:
    def __init__(self, ref_dir=REF_DIR, key_path=KEY_PATH, key=None):
        self.key = key if key is not None else self._load_key(key_path)
        self.tranco = self._load_tranco(os.path.join(ref_dir, "top-1m.csv"))
        self.geo_country = self._open_mmdb(os.path.join(ref_dir, "dbip-country.mmdb"))
        self.geo_asn = self._open_mmdb(os.path.join(ref_dir, "dbip-asn.mmdb"))
        self.lid = self._load_lid(os.path.join(ref_dir, "lid.176.ftz"))
        brand_domains = {d for ds in refs.BRANDS.values() for d in ds}
        self.clear_domains = brand_domains | refs.FREEMAIL | refs.SHORTENERS | set(refs.ESP_DOMAINS)
        self.brand_domains = brand_domains

    # ---- loading -------------------------------------------------------------------------
    @staticmethod
    def _load_key(path):
        if os.path.exists(path):
            return open(path, "rb").read().strip()
        raise FileNotFoundError(f"hashing key missing at {path}; create it with mailrow.context.make_key()")

    @staticmethod
    def _load_tranco(path):
        if not os.path.exists(path):
            return {}
        with open(path, newline="") as fh:
            return {row[1].lower(): int(row[0]) for row in csv.reader(fh)}

    @staticmethod
    def _open_mmdb(path):
        if not os.path.exists(path):
            return None
        import maxminddb
        return maxminddb.open_database(path)

    @staticmethod
    def _load_lid(path):
        if not os.path.exists(path):
            return None
        import fasttext
        return fasttext.load_model(path)

    # ---- lookups -------------------------------------------------------------------------
    def rank(self, domain):
        """Tranco rank of the registrable domain, 0 when outside the top million."""
        return self.tranco.get(registrable(domain), 0)

    def is_clear(self, domain):
        """Domains kept readable after hashing: brands, free mail, shorteners, bulk services, top 100k."""
        reg = registrable(domain)
        return reg in self.clear_domains or 0 < self.tranco.get(reg, 0) <= 100_000

    def geo(self, ip):
        out = {"country": "", "asn": 0, "asn_org": ""}
        if not ip:
            return out
        try:
            if self.geo_country:
                r = self.geo_country.get(ip) or {}
                out["country"] = (r.get("country") or {}).get("iso_code", "") or ""
            if self.geo_asn:
                r = self.geo_asn.get(ip) or {}
                out["asn"] = int(r.get("autonomous_system_number") or 0)
                out["asn_org"] = r.get("autonomous_system_organization") or ""
        except ValueError:
            pass
        return out

    def language(self, text):
        if not self.lid or not text or len(text.strip()) < 20:
            return "", 0.0
        labels, probs = self.lid.predict(" ".join(text[:2000].split()), k=1)
        return labels[0].replace("__label__", ""), float(probs[0])

    # ---- hashing -------------------------------------------------------------------------
    def h(self, value, n=12):
        """Keyed hash: the same input gives the same token in every source, and it can't be reversed
        without the key, which never leaves the data machine."""
        return hmac.new(self.key, value.lower().encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:n]

    def pseudo_domain(self, domain):
        domain = (domain or "").lower().strip(".")
        if not domain:
            return ""
        if is_ip(domain):
            return "ip_" + self.h(domain)
        reg = registrable(domain)
        if self.is_clear(reg):
            return reg
        return "d_" + self.h(reg)

    def pseudo_address(self, addr):
        """local part always hashed, domain kept only when it is public (see is_clear)."""
        addr = (addr or "").strip().lower()
        if "@" not in addr:
            return "a_" + self.h(addr) if addr else ""
        local, _, dom = addr.rpartition("@")
        return f"u_{self.h(local + '@' + dom, 10)}@{self.pseudo_domain(dom)}"

    def pseudo_ip(self, ip):
        return "ip_" + self.h(ip) if ip else ""


def is_ip(s):
    try:
        ipaddress.ip_address(s.strip("[]"))
        return True
    except ValueError:
        return False


def make_key(path=KEY_PATH):
    """Create the hashing key once, readable only by its owner. Never prints it."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(os.urandom(32).hex().encode())
    return path
