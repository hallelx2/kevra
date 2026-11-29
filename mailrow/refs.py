"""Reference lists the parser checks against: brands, free mail, bulk senders, shorteners,
filter-verdict headers, risky file types.

Hand-kept and small on purpose. The large lists (Tranco popularity, DB-IP country and network)
are files on the data machine, loaded by `context.py`.
"""

# Brand name as it appears in a display name or a domain label -> the domains it really sends from.
# Covers the brands phishing imitates most (banks, payments, mail, cloud, shipping, shops, social),
# plus the Nigerian banks and services the author's mail is likely to see.
BRANDS = {
    "paypal": ["paypal.com", "paypal.co.uk", "paypal-communication.com"],
    "apple": ["apple.com", "icloud.com", "me.com", "itunes.com"],
    "icloud": ["icloud.com", "apple.com"],
    "microsoft": ["microsoft.com", "outlook.com", "live.com", "office.com", "office365.com", "microsoftonline.com", "hotmail.com"],
    "outlook": ["outlook.com", "microsoft.com", "live.com", "hotmail.com"],
    "office365": ["microsoft.com", "office.com", "office365.com"],
    "onedrive": ["microsoft.com", "onedrive.com", "live.com"],
    "sharepoint": ["microsoft.com", "sharepoint.com"],
    "google": ["google.com", "gmail.com", "googlemail.com", "youtube.com", "accounts.google.com"],
    "gmail": ["gmail.com", "google.com", "googlemail.com"],
    "youtube": ["youtube.com", "google.com"],
    "amazon": ["amazon.com", "amazon.co.uk", "amazon.de", "amazonses.com", "amazon.ca", "amazon.in", "aws.amazon.com", "amazonaws.com"],
    "aws": ["amazon.com", "amazonaws.com", "aws.amazon.com"],
    "netflix": ["netflix.com"],
    "facebook": ["facebook.com", "facebookmail.com", "meta.com", "fb.com"],
    "instagram": ["instagram.com", "facebookmail.com", "mail.instagram.com"],
    "whatsapp": ["whatsapp.com", "facebookmail.com"],
    "meta": ["meta.com", "facebook.com", "facebookmail.com"],
    "linkedin": ["linkedin.com"],
    "twitter": ["twitter.com", "x.com"],
    "dropbox": ["dropbox.com", "dropboxmail.com"],
    "docusign": ["docusign.com", "docusign.net"],
    "adobe": ["adobe.com"],
    "zoom": ["zoom.us"],
    "slack": ["slack.com", "slackhq.com"],
    "github": ["github.com"],
    "wellsfargo": ["wellsfargo.com", "wf.com"],
    "chase": ["chase.com", "jpmorgan.com", "jpmchase.com"],
    "bankofamerica": ["bankofamerica.com", "bofa.com", "ealerts.bankofamerica.com"],
    "citibank": ["citi.com", "citibank.com"],
    "citi": ["citi.com", "citibank.com"],
    "hsbc": ["hsbc.com", "hsbc.co.uk"],
    "barclays": ["barclays.com", "barclays.co.uk"],
    "lloyds": ["lloydsbank.com", "lloydsbank.co.uk"],
    "natwest": ["natwest.com"],
    "santander": ["santander.com", "santander.co.uk"],
    "americanexpress": ["americanexpress.com", "aexp.com"],
    "amex": ["americanexpress.com", "aexp.com"],
    "visa": ["visa.com"],
    "mastercard": ["mastercard.com"],
    "ebay": ["ebay.com", "ebay.co.uk"],
    "walmart": ["walmart.com"],
    "fedex": ["fedex.com"],
    "dhl": ["dhl.com", "dhl.de"],
    "ups": ["ups.com"],
    "usps": ["usps.com"],
    "royalmail": ["royalmail.com"],
    "irs": ["irs.gov"],
    "hmrc": ["hmrc.gov.uk", "gov.uk"],
    "coinbase": ["coinbase.com"],
    "binance": ["binance.com"],
    "metamask": ["metamask.io"],
    "steam": ["steampowered.com", "steamcommunity.com"],
    "spotify": ["spotify.com"],
    "uber": ["uber.com"],
    "airbnb": ["airbnb.com"],
    "booking": ["booking.com"],
    "stripe": ["stripe.com"],
    "intuit": ["intuit.com"],
    "quickbooks": ["intuit.com"],
    "norton": ["norton.com", "nortonlifelock.com"],
    "mcafee": ["mcafee.com"],
    "yahoo": ["yahoo.com", "yahoo.co.uk", "yahoomail.com"],
    "aol": ["aol.com"],
    "verizon": ["verizon.com", "verizonwireless.com"],
    "att": ["att.com", "att.net"],
    "comcast": ["comcast.com", "comcast.net", "xfinity.com"],
    "xfinity": ["xfinity.com", "comcast.net"],
    "gtbank": ["gtbank.com"],
    "zenithbank": ["zenithbank.com"],
    "firstbank": ["firstbanknigeria.com"],
    "accessbank": ["accessbankplc.com"],
    "uba": ["ubagroup.com"],
    "opay": ["opayweb.com", "opay-inc.com"],
    "kuda": ["kuda.com", "kudabank.com"],
    "paystack": ["paystack.com"],
    "flutterwave": ["flutterwave.com"],
    "mtn": ["mtn.com", "mtnonline.com", "mtn.ng"],
    "airtel": ["airtel.com", "airtel.com.ng"],
    "jamb": ["jamb.gov.ng"],
    "dhlexpress": ["dhl.com"],
    "western union": ["westernunion.com"],
    "westernunion": ["westernunion.com"],
    "moneygram": ["moneygram.com"],
}

# Free mail: an address anyone can register. A free-mail sender claiming to be a company is a who-signal.
FREEMAIL = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.fr", "yahoo.co.in", "ymail.com", "rocketmail.com",
    "hotmail.com", "hotmail.co.uk", "hotmail.fr", "outlook.com", "live.com", "msn.com", "aol.com", "aim.com",
    "icloud.com", "me.com", "mac.com", "mail.com", "gmx.com", "gmx.de", "gmx.net", "web.de", "yandex.com", "yandex.ru",
    "mail.ru", "inbox.ru", "list.ru", "bk.ru", "rambler.ru", "protonmail.com", "proton.me", "pm.me", "tutanota.com",
    "zoho.com", "zohomail.com", "qq.com", "163.com", "126.com", "sina.com", "sohu.com", "rediffmail.com",
    "lycos.com", "excite.com", "juno.com", "netzero.net", "earthlink.net", "hushmail.com", "fastmail.com",
    "usa.net", "email.com", "consultant.com", "post.com", "europe.com", "naver.com", "daum.net", "hanmail.net",
    "libero.it", "virgilio.it", "tiscali.it", "orange.fr", "wanadoo.fr", "free.fr", "laposte.net", "t-online.de",
    "seznam.cz", "wp.pl", "o2.pl", "interia.pl", "onet.pl", "btinternet.com", "sky.com", "talktalk.net",
    "comcast.net", "verizon.net", "att.net", "sbcglobal.net", "bellsouth.net", "cox.net", "charter.net",
    "yahoo.com.ng", "yahoo.ca", "yahoo.com.au", "yahoo.de", "yahoo.es", "yahoo.it", "hotmail.de", "hotmail.it",
    "hotmail.es", "outlook.fr", "live.co.uk", "live.fr", "inbox.com", "gawab.com", "myway.com", "netscape.net",
}

# Link shorteners hide where a link goes.
SHORTENERS = {
    "bit.ly", "bitly.com", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "rb.gy", "tiny.cc", "t.ly", "bl.ink", "short.io", "lnkd.in", "s.id", "v.gd", "x.co", "qr.ae",
    "soo.gd", "clck.ru", "u.to", "shorte.st", "adf.ly", "bc.vc", "ouo.io", "trib.al", "dlvr.it", "ift.tt",
    "fb.me", "youtu.be", "amzn.to", "amzn.eu", "wp.me", "tr.im", "snip.ly", "mcaf.ee", "su.pr", "1url.com",
    "tinyurl.co", "shrtco.de", "linktr.ee", "lnk.to", "hyperurl.co", "rotf.lol", "surl.li", "urlz.fr",
}

# Bulk-sending services, recognised by a header they add or a domain in Return-Path / Received.
# A sending pattern, never a verdict.
ESP_HEADERS = {
    "x-ses-outgoing": "amazon_ses", "x-sg-eid": "sendgrid", "x-sg-id": "sendgrid", "x-mailgun-sid": "mailgun",
    "x-mailgun-tag": "mailgun", "x-mc-user": "mailchimp", "x-mandrill-user": "mandrill", "x-campaign": "generic_campaign",
    "x-campaignid": "generic_campaign", "x-sfmc-stack": "salesforce_mc", "x-pm-message-id": "postmark",
    "x-pm-tag": "postmark", "x-hs-cid": "hubspot", "x-mailjet-campaign": "mailjet", "x-mjml": "mailjet",
    "x-ms-exchange-crosstenant-network-message-id": None, "x-klaviyo-message-id": "klaviyo",
    "x-sib-id": "sendinblue", "x-brevo-id": "sendinblue", "x-cmail-messageid": "campaign_monitor",
    "x-zoho-campaigns": "zoho_campaigns", "x-feedback-id": "generic_feedback", "x-mailer-lid": "generic_campaign",
    "x-emarsys-identify": "emarsys", "x-marketo-messageid": "marketo", "x-sparkpost-id": "sparkpost",
    "x-msys-api": "sparkpost", "x-constantcontact": "constant_contact", "x-roving-id": "constant_contact",
    "x-convertkit-id": "convertkit", "x-substack-id": None, "x-mailerlite-id": "mailerlite",
}
ESP_DOMAINS = {
    "amazonses.com": "amazon_ses", "sendgrid.net": "sendgrid", "sendgrid.com": "sendgrid", "mailgun.org": "mailgun",
    "mailgun.net": "mailgun", "mcsv.net": "mailchimp", "mcdlv.net": "mailchimp", "rsgsv.net": "mailchimp",
    "mailchimpapp.net": "mailchimp", "mandrillapp.com": "mandrill", "exacttarget.com": "salesforce_mc",
    "sfmc-mail.com": "salesforce_mc", "postmarkapp.com": "postmark", "mtasv.net": "postmark", "hubspotemail.net": "hubspot",
    "hs-email.net": "hubspot", "mailjet.com": "mailjet", "klaviyomail.com": "klaviyo", "sendinblue.com": "sendinblue",
    "brevosend.com": "sendinblue", "createsend.com": "campaign_monitor", "cmail19.com": "campaign_monitor",
    "cmail20.com": "campaign_monitor", "sparkpostmail.com": "sparkpost", "constantcontact.com": "constant_contact",
    "ccsend.com": "constant_contact", "substack.com": "substack", "mailerlite.com": "mailerlite",
    "convertkit-mail.com": "convertkit", "ckespa.com": "convertkit", "emarsys.net": "emarsys", "mktomail.com": "marketo",
    "beehiiv.com": "beehiiv", "mail.beehiiv.com": "beehiiv", "customeriomail.com": "customer_io", "intercom-mail.com": "intercom",
    "zcsend.net": "zoho_campaigns", "bounces.google.com": "google_groups_or_notifications",
}

# Headers a receiving filter or mail client wrote: another system's verdict, or mailbox state.
# They are removed before any feature is computed (feature-inventory section 5).
VERDICT_HEADER_PREFIXES = (
    "x-spam", "x-bogosity", "x-virus", "x-ironport-anti-spam", "x-ironport-av", "x-antispam", "x-anti-spam",
    "x-forefront-antispam", "x-microsoft-antispam", "x-ms-exchange-organization-scl", "x-ms-exchange-organization-pcl",
    "x-ms-exchange-organization-antispam", "x-barracuda", "x-proofpoint-spam", "x-proofpoint-virus", "x-mimecast-spam",
    "x-junk", "x-uce", "x-dspam", "x-crm114", "x-spamd", "x-quarantine", "x-amavis", "x-policyd", "x-greylist",
    "x-phishing", "x-gmail-labels", "x-gm-", "x-original-spam", "x-spamscore", "x-scanned-by", "x-av-checked",
    "x-mailscanner", "x-sophos", "x-trendmicro", "x-tm-as", "x-sonicwall", "x-cmae", "x-razor", "x-pyzor",
)
MAILBOX_STATE_HEADERS = {"status", "x-status", "x-keywords", "x-uid", "x-imap", "x-imapbase", "x-mozilla-status",
                         "x-mozilla-status2", "x-mozilla-keys", "x-evolution", "lines", "content-length", "x-label"}

EXECUTABLE_EXT = {"exe", "scr", "com", "pif", "bat", "cmd", "vbs", "vbe", "js", "jse", "wsf", "wsh", "msi", "msp",
                  "ps1", "psm1", "hta", "cpl", "jar", "lnk", "reg", "dll", "sys", "apk", "app", "dmg", "pkg", "sh",
                  "elf", "bin", "gadget", "inf", "msc", "scf", "url", "chm", "iqy", "slk", "appx", "msix", "xll"}
MACRO_EXT = {"docm", "dotm", "xlsm", "xltm", "xlam", "pptm", "potm", "ppam", "ppsm", "sldm", "doc", "dot", "xls",
             "xlt", "xla", "ppt", "pps", "pot", "rtf", "one", "pub"}
ARCHIVE_EXT = {"zip", "rar", "7z", "gz", "tgz", "bz2", "xz", "tar", "cab", "arj", "lzh", "ace", "z", "uue", "img",
               "iso", "vhd", "vhdx"}
DOCUMENT_EXT = {"pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "rtf", "txt", "csv"}
HTML_EXT = {"htm", "html", "shtml", "xhtml", "svg", "mht", "mhtml"}
IMAGE_EXT = {"jpg", "jpeg", "png", "gif", "bmp", "webp", "tif", "tiff", "heic", "ico"}
