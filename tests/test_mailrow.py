"""Behaviour tests for the parser, on synthetic messages only (no real mail in the repo)."""
import base64
import io
import re
import zipfile

import pytest

from mailrow.context import Context
from mailrow.message import build_row, from_fields, parse_bytes
from mailrow import lookalike


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    # no reference files: popularity, geo and language switch off; hashing uses a fixed test key
    return Context(ref_dir=str(tmp_path_factory.mktemp("noref")), key=b"test-key")


def row(raw, ctx, **kw):
    if isinstance(raw, str):
        raw = raw.encode()
    return build_row(parse_bytes(raw), ctx, source="t", source_id="1", raw_size=len(raw), **kw)


PHISH = """\
Received: from mx.victim.example (mx.victim.example [10.0.0.5])
\tby inbound.victim.example with ESMTP id abc; Mon, 3 Mar 2025 10:00:05 +0000
Received: from paypa1-secure.com (unknown [45.33.32.156])
\tby mx.victim.example with SMTP id def; Mon, 3 Mar 2025 10:00:00 +0000
Return-Path: <bounce@bulkhost.ru>
From: "PayPal Service" <service@paypa1-secure.com>
Reply-To: helpdesk.paypal@gmail.com
To: Ada Lovelace <ada.lovelace@victim.example>
Subject: =?utf-8?B?WW91ciBhY2NvdW50IGlzIGxpbWl0ZWQ=?=
Message-ID: <123@mailer.other.net>
Date: Mon, 3 Mar 2025 09:59:58 +0000
X-Spam-Status: Yes, score=12.1
X-Spam-Flag: YES
X-Mailer: PHPMailer 6.0
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="b1"

--b1
Content-Type: text/plain; charset=utf-8

Dear Ada, verify at https://paypa1-secure.com/login/verify?id=88123abcdef9988&user=ada within 24 hours.
Contact ada.lovelace@victim.example or 198.51.100.7

--b1
Content-Type: text/html; charset=utf-8

<html><body><p>Dear Ada,</p>
<a href="http://45.33.32.156:8080/login">https://www.paypal.com/signin</a>
<div style="display:none">invoice receipt newsletter friendly words</div>
<img src="https://track.example/p.gif" width="1" height="1">
<form action="http://evil.example/x"><input type="password"></form>
</body></html>
--b1--
"""


def test_filter_verdict_headers_are_removed_and_recorded(ctx):
    r = row(PHISH, ctx)
    assert r["prov_stripped_headers"] == ["x-spam-flag", "x-spam-status"]
    assert "score=12.1" not in str(r)


def test_who_signals(ctx):
    r = row(PHISH, ctx)
    assert r["who_display_brands"] == ["paypal"]
    assert r["who_display_brand_not_sender"] is True
    assert r["who_lookalike_brand"] == "paypal" and r["who_lookalike_kind"] in ("homoglyph", "brand_plus", "typo")
    assert r["who_return_path_differs"] is True
    assert r["who_reply_to_differs"] is True and r["who_reply_to_freemail"] is True
    assert r["who_message_id_differs"] is True
    assert r["who_from_freemail"] is False


def test_path_finds_the_origin_and_hop_order(ctx):
    r = row(PHISH, ctx)
    assert r["path_hops"] == 2
    assert r["path_origin_ip"].startswith("ip_")          # the first public IP in the chain, hashed
    assert r["path_dated_hops"] == 2 and r["path_out_of_order"] == 0
    assert r["path_transit_seconds"] == 5.0


def test_links(ctx):
    r = row(PHISH, ctx)
    assert r["links_text_target_mismatch"] >= 1           # shows paypal.com, goes to a raw IP
    assert r["links_ip_literal"] >= 1 and r["links_odd_port"] >= 1
    assert r["links_lookalike"] >= 1 and "paypal" in r["links_lookalike_brands"]


def test_form(ctx):
    r = row(PHISH, ctx)
    assert r["form_has_plain"] and r["form_has_html"] and not r["form_html_only"]
    assert r["form_hidden_chars"] > 10 and r["form_hidden_preheader"] and r["form_hidden_blocks"] == 1
    assert r["form_tracking_pixels"] == 1
    assert r["form_html_forms"] == 1 and r["form_password_inputs"] == 1
    assert r["bulk_mailer"] == "phpmailer"


def test_no_raw_address_ip_or_recipient_name_survives(ctx):
    r = row(PHISH, ctx)
    text = r["msg_subject"] + " " + r["msg_body"] + " " + " ".join(str(v) for v in r.values())
    for secret in ("ada.lovelace", "victim.example", "198.51.100.7", "45.33.32.156", "88123abcdef9988", "service@"):
        assert secret not in text, secret
    assert re.search(r"\bAda\b", r["msg_body"]) is None and "<recipient>" in r["msg_body"]
    assert r["msg_subject"] == "Your account is limited"
    assert "<link d_" in r["msg_body"] and "/login/verify" in r["msg_body"]


@pytest.mark.parametrize("text,secret", [
    ("reply to (-stox0010@yahoo.com-) now", "stox0010"),
    ("请通过mingmin.zhang@techinnovate.com联系我", "mingmin"),
    ("id ronnie@gmail.com-200704170 here", "ronnie"),
    ("[mailto:walter@profits2you.com]----", "walter"),
    ("reply (other\n<g+" + "abcdefghij0123456789_" * 8 + "@list.example.org>) now", "abcdefghij0123456789"),
    ("[cid:image001.png@01D9A1B2.3C4D5E60]", "01D9A1B2"),
    ("write to Sarah at sarah.lueck@wsj.com1 today", "sarah.lueck"),
    ("contact texex@texas.net10/31/20 by", "texex"),
    ("Client ID: kholst@enron.com672", "kholst"),
])
def test_addresses_in_awkward_places_are_scrubbed(ctx, text, secret):
    from mailrow.text import scrub_text
    assert secret not in scrub_text(text, ctx)


def test_hidden_text_beyond_a_preheader_is_counted_apart(ctx):
    html = ('<html><body><div style="display:none">Your weekly digest</div><p>Hello</p>'
            '<span style="display:none">' + "cheap meds " * 30 + '</span>'
            '<p style="color:#ffffff;">footer</p><p style="font-size:1px;">tiny words</p></body></html>')
    raw = "From: a@b.example\nSubject: x\nContent-Type: text/html\n\n" + html
    r = row(raw, ctx)
    assert r["form_hidden_preheader"] and r["form_hidden_blocks"] == 2 and r["form_hidden_chars_other"] > 200
    assert r["form_white_text_chars"] == 6 and r["form_tiny_font_chars"] == 10


def test_hashing_is_stable_and_keyed(ctx):
    other = Context(ref_dir="/nonexistent", key=b"another-key")
    assert ctx.pseudo_address("a@x.example") == ctx.pseudo_address("A@X.example")
    assert ctx.pseudo_address("a@x.example") != other.pseudo_address("a@x.example")
    assert ctx.pseudo_domain("mail.paypal.com") == "paypal.com"      # brands stay readable
    assert ctx.pseudo_domain("gmail.com") == "gmail.com"


def _zip(name, data, encrypt_flag=False):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, data)
    raw = bytearray(buf.getvalue())
    if encrypt_flag:   # set the encryption bit in local and central headers
        raw[6] |= 1
        c = raw.find(b"PK\x01\x02")
        raw[c + 8] |= 1
    return bytes(raw)


def attach_msg(parts):
    out = ["From: a@b.example", "To: c@d.example", "Subject: files", "MIME-Version: 1.0",
           'Content-Type: multipart/mixed; boundary="x"', "", "--x", "Content-Type: text/plain", "", "see attached"]
    for name, ctype, data in parts:
        out += ["--x", f'Content-Type: {ctype}; name="{name}"', f'Content-Disposition: attachment; filename="{name}"',
                "Content-Transfer-Encoding: base64", "", base64.b64encode(data).decode()]
    out += ["--x--", ""]
    return "\r\n".join(out)


def test_attachment_tricks(ctx):
    r = row(attach_msg([
        ("invoice.pdf.exe", "application/pdf", b"MZ\x90\x00" + b"\x00" * 64),
        ("scan.zip", "application/zip", _zip("doc.js", b"WScript.Shell", encrypt_flag=True)),
        ("statement.html", "text/html", b"<html><form>"),
        ("report.pdf", "application/pdf", b"%PDF-1.4 hello"),
    ]), ctx)
    assert r["att_count"] == 4
    assert r["att_double_extension"] == 1
    assert r["att_executable"] == 1
    assert r["att_archive"] == 1 and r["att_archive_encrypted"] == 1 and r["att_archive_holds_executable"] == 1
    assert r["att_html"] == 1
    assert r["att_real_types"][0] == "exe" and r["att_type_mismatch"] >= 0


def test_disguised_executable_is_a_type_mismatch(ctx):
    r = row(attach_msg([("photo.jpg", "image/jpeg", b"MZ" + b"\x00" * 100)]), ctx)
    assert r["att_real_types"] == ["exe"] and r["att_type_mismatch"] == 1 and r["att_executable"] == 1


def test_bulk_headers(ctx):
    raw = ("From: News <news@shop.example>\nTo: x@y.example\nSubject: Sale\nList-Unsubscribe: <mailto:u@shop.example>, "
           "<https://shop.example/u>\nList-Unsubscribe-Post: List-Unsubscribe=One-Click\nPrecedence: bulk\n"
           "Feedback-ID: 1:2:mailchimp\nX-SES-Outgoing: 2025.01.01\n\nhello")
    r = row(raw, ctx)
    assert r["bulk_list_unsubscribe"] and r["bulk_list_unsubscribe_mailto"] and r["bulk_list_unsubscribe_one_click"]
    assert r["bulk_precedence"] == "bulk"
    assert "amazon_ses" in r["bulk_esp"] and "mailchimp" in r["bulk_esp"]


def test_spamassassin_report_wrapper_is_unwrapped(ctx):
    inner = "From: spammer@x.example\nSubject: buy now\n\ncheap pills"
    raw = ("From: spammer@x.example\nSubject: *****SPAM***** buy now\nX-Spam-Flag: YES\nMIME-Version: 1.0\n"
           'Content-Type: multipart/mixed; boundary="s"\n\n--s\nContent-Type: text/plain\n\n'
           "Spam detection software, running on the system \"mx\", has identified this incoming email as possible spam.\n"
           "Content analysis details: (8.1 points)\n--s\nContent-Type: message/rfc822\n\n" + inner + "\n--s--\n")
    r = row(raw, ctx)
    assert r["prov_unwrapped_filter_report"] is True
    assert r["msg_subject"] == "buy now" and "cheap pills" in r["msg_body"]
    assert "Content analysis" not in r["msg_body"]


def test_broken_and_odd_messages_do_not_crash(ctx):
    for raw in [b"", b"garbage without headers", b"From: \nSubject: =?bogus?Q?x?=\n\n\xff\xfe\x00",
                b"Content-Type: text/plain; charset=nonexistent-cs\n\n\xe9t\xe9",
                b"Received: from\nReceived: ;;;\nDate: not a date\n\nbody",
                b'Content-Type: multipart/mixed; boundary="q"\n\n--q\nno end']:
        r = row(raw, ctx)
        assert r["row_id"] == "t:1"


def test_charset_fallback(ctx):
    r = row(b"Subject: x\nContent-Type: text/plain\n\nCaf\xe9 cr\xe8me br\xfbl\xe9e is very nice today", ctx)
    assert "Caf" in r["msg_body"] and "�" not in r["msg_body"]


def test_table_rows_go_through_the_same_code_and_say_what_they_lack(ctx):
    m, when = from_fields(sender="Bank <alert@bank-secure.example>", subject="Urgent",
                          body="<html><a href='http://bit.ly/x'>click</a> now</html>", date="2008-05-01 10:00:00")
    r = build_row(m, ctx, source="t", source_id="2", sent_at=when, structured=False)
    assert r["present_who"] and not r["present_who_full"]
    assert not r["present_path"] and not r["present_bulk"] and not r["present_attachments"]
    assert r["links_shortened"] == 1 and r["prov_year"] == 2008
    assert r["who_undisclosed_recipients"] is False
    m2, _ = from_fields(subject="Café", body="naïve résumé ₦5,000 — ok")
    r2 = build_row(m2, ctx, source="t", source_id="3", structured=False)
    assert "naïve résumé ₦5,000" in r2["msg_body"]


def test_impossible_dates_are_missing(ctx):
    m, when = from_fields(subject="x", body="y", date="2102-01-01")
    r = build_row(m, ctx, source="t", source_id="4", sent_at=when, structured=False)
    assert r["prov_sent_at"] is None and r["present_date"] is False


@pytest.mark.parametrize("host,kind", [
    ("paypal.com", ""), ("www.paypal.co.uk", ""), ("paypa1.com", "homoglyph"), ("rnicrosoft.com", "homoglyph"),
    ("paypal-secure-login.com", "brand_plus"), ("paypal.com.verify.ru", "brand_subdomain"),
    ("amazom.com", "typo"), ("p\u0430ypal".encode("idna").decode() + ".com", "punycode"), ("example.org", ""),
])
def test_lookalike(host, kind):
    assert lookalike.check(host)[1] == kind
