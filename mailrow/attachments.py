"""What is attached: declared type, real type from the bytes, and the tricks (double extensions,
macro documents, archives, encrypted zips, HTML attachments)."""
import hashlib
import io
import re
import zipfile

import puremagic

from . import refs
from .headers import decode

SNIFF = [  # (magic prefix, kind) checked before puremagic, for the formats that matter most here
    (b"MZ", "exe"), (b"\x7fELF", "elf"), (b"PK\x03\x04", "zip"), (b"Rar!", "rar"), (b"7z\xbc\xaf", "7z"),
    (b"%PDF", "pdf"), (b"\xd0\xcf\x11\xe0", "ole"), (b"{\\rtf", "rtf"), (b"\x1f\x8b", "gz"),
    (b"\x89PNG", "png"), (b"\xff\xd8\xff", "jpg"), (b"GIF8", "gif"), (b"CD001", "iso"),
]


def real_type(data):
    head = data[:16]
    for magic, kind in SNIFF:
        if head.startswith(magic):
            if kind == "zip":
                return _zip_kind(data)
            return kind
    if data[32769:32774] == b"CD001":
        return "iso"
    lowered = data[:512].lstrip().lower()
    if lowered.startswith((b"<!doctype html", b"<html", b"<head", b"<body", b"<script", b"<svg", b"<form")):
        return "html"
    try:
        ext = puremagic.from_string(data[:4096])
        return ext.lstrip(".").lower() if ext else "unknown"
    except Exception:
        return "unknown"


def _zip_kind(data):
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        names = z.namelist()
    except Exception:
        return "zip"
    if "word/document.xml" in names:
        return "docm" if "word/vbaProject.bin" in names else "docx"
    if "xl/workbook.xml" in names:
        return "xlsm" if "xl/vbaProject.bin" in names else "xlsx"
    if "ppt/presentation.xml" in names:
        return "pptm" if "ppt/vbaProject.bin" in names else "pptx"
    if "META-INF/MANIFEST.MF" in names:
        return "jar"
    return "zip"


def _ext(name):
    parts = [p for p in name.lower().strip().strip('"').split(".")[1:] if p]
    return [re.sub(r"[^a-z0-9]", "", p) for p in parts]


def _zip_facts(data):
    """Encrypted members, and what the archive holds."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = z.infolist()
    except Exception:
        return False, []
    enc = any(i.flag_bits & 0x1 for i in infos)
    inner = [e for i in infos[:200] for e in _ext(i.filename)[-1:]]
    return enc, inner


def attachments(msg):
    items = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disp = (part.get_content_disposition() or "").lower()
        fname = decode(part.get_filename() or "")
        ctype = part.get_content_type().lower()
        is_att = disp == "attachment" or bool(fname) or ctype in ("message/rfc822",) or (
            not ctype.startswith(("text/plain", "text/html")) and not ctype.startswith("multipart/") and disp != "inline"
            and not ctype.startswith("image/"))
        inline_img = ctype.startswith("image/") and not fname
        if not is_att or inline_img:
            continue
        try:
            data = part.get_payload(decode=True) or b""
        except Exception:
            data = b""
        items.append((fname, ctype, data))

    exts, real, declared = [], [], []
    double_ext = executable = macro = archive = html_att = encrypted_zip = mismatch = ics = eml = 0
    inner_exec = 0
    total = 0
    hashes = []
    for fname, ctype, data in items:
        e = _ext(fname)
        last = e[-1] if e else ""
        kind = real_type(data) if data else "empty"
        exts.append(last)
        real.append(kind)
        declared.append(ctype)
        total += len(data)
        if data:
            hashes.append(hashlib.sha256(data).hexdigest()[:16])
        if len(e) >= 2 and e[-2] in (refs.DOCUMENT_EXT | refs.IMAGE_EXT) and last in (refs.EXECUTABLE_EXT | refs.ARCHIVE_EXT | refs.HTML_EXT):
            double_ext += 1
        if last in refs.EXECUTABLE_EXT or kind in ("exe", "elf", "jar"):
            executable += 1
        if last in refs.MACRO_EXT or kind in ("docm", "xlsm", "pptm", "ole"):
            macro += 1
        if last in refs.ARCHIVE_EXT or kind in ("zip", "rar", "7z", "gz", "iso"):
            archive += 1
            if kind == "zip":
                enc, inner = _zip_facts(data)
                encrypted_zip += int(enc)
                inner_exec += sum(1 for x in inner if x in refs.EXECUTABLE_EXT or x in ("js", "vbs", "lnk", "hta"))
        if last in refs.HTML_EXT or kind == "html":
            html_att += 1
        if last == "ics" or ctype == "text/calendar":
            ics += 1
        if ctype == "message/rfc822" or last == "eml":
            eml += 1
        if last and kind not in ("unknown", "empty") and not _consistent(last, kind):
            mismatch += 1
    return {
        "att_present": bool(items),
        "att_count": len(items),
        "att_total_bytes": total,
        "att_extensions": exts,
        "att_real_types": real,
        "att_declared_types": declared,
        "att_double_extension": double_ext,
        "att_executable": executable,
        "att_macro_capable": macro,
        "att_archive": archive,
        "att_archive_encrypted": encrypted_zip,
        "att_archive_holds_executable": inner_exec,
        "att_html": html_att,
        "att_calendar": ics,
        "att_attached_email": eml,
        "att_type_mismatch": mismatch,
        "att_sha256_16": hashes,
    }


_FAMILY = {
    "jpg": {"jpg", "jpeg", "jpe", "jfif"}, "png": {"png"}, "gif": {"gif"}, "pdf": {"pdf"}, "zip": {"zip"},
    "docx": {"docx", "docm", "dotx"}, "xlsx": {"xlsx", "xlsm"}, "pptx": {"pptx", "pptm"}, "docm": {"docm", "docx"},
    "xlsm": {"xlsm", "xlsx"}, "pptm": {"pptm", "pptx"}, "ole": {"doc", "xls", "ppt", "msg", "dot", "xlt", "pps", "pub", "one", "msi"},
    "exe": {"exe", "scr", "com", "pif", "dll", "cpl", "sys", "msi"}, "rar": {"rar"}, "7z": {"7z"}, "gz": {"gz", "tgz"},
    "rtf": {"rtf", "doc"}, "html": {"htm", "html", "shtml", "xhtml", "svg", "mht", "mhtml"}, "iso": {"iso", "img"},
    "jar": {"jar"}, "elf": {"elf", "bin", "so"},
}


def _consistent(ext, kind):
    fam = _FAMILY.get(kind)
    if fam is None:
        return True   # a kind we don't judge
    return ext in fam
