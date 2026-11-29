"""Build the page the author checks Claude's gold labels on.

    python scripts/gold_review_page.py data/gold_review

Reads gold_for_label.jsonl (the emails), labels_claude_*.jsonl (Claude's blind labels) and gold_clef.json
(Clef's labels, shown only on this page, never to the labellers). Writes review.html next to them: one card
per email, the ones where Claude and Clef disagree or Claude was unsure first. The author clicks Agree or
picks another intent; choices stay in the browser and Export saves them as gold_review_author.json, which
becomes the final gold label. data/ is gitignored, so the mail never enters the repo.
"""
import glob
import html
import json
import os
import sys

CLASSES = ["malware_delivery", "credential_phishing", "impersonation", "extortion", "advance_fee_fraud",
           "transactional", "marketing", "bulk_unsolicited", "cold_outreach", "personal_or_work"]

d = sys.argv[1]
emails = {json.loads(l)["row_id"]: json.loads(l) for l in open(os.path.join(d, "gold_for_label.jsonl"))}
clef = json.load(open(os.path.join(d, "gold_clef.json")))
claude = {}
for p in sorted(glob.glob(os.path.join(d, "labels_claude_*.jsonl"))):
    for l in open(p):
        r = json.loads(l)
        claude[r["row_id"]] = r
missing = sorted(set(emails) - set(claude))
rows = []
for rid, e in emails.items():
    c = claude.get(rid)
    if c is None:
        continue
    disagree = c["intent"] != clef[rid]["intent"]
    rank = (0 if disagree else 1, {"low": 0, "medium": 1, "high": 2}.get(c.get("confidence"), 1), rid)
    rows.append((rank, rid, e, c, clef[rid], disagree))
rows.sort(key=lambda x: x[0])
n_dis = sum(r[5] for r in rows)

def card(i, rid, e, c, k, disagree):
    opts = "".join(f'<option value="{x}"{" selected" if x == c["intent"] else ""}>{x}</option>' for x in CLASSES)
    flag = '<span class="tag dis">Claude ≠ Clef</span>' if disagree else ""
    conf = f'<span class="tag c-{c.get("confidence","medium")}">{c.get("confidence","")}</span>'
    src = "your Gmail" if e["gmail"] else "public corpus"
    return f'''<article class="card" data-id="{html.escape(rid)}" data-claude="{c["intent"]}">
<header><b>{i}.</b> {flag} {conf} <span class="muted">{src} · {html.escape(rid)}</span></header>
<pre class="head">{html.escape(e["head"])}</pre>
<details><summary>facts and history</summary><pre>{html.escape(e["facts"])}{html.escape(e["history"])}</pre></details>
<pre class="body">{html.escape(e["body"][:2500])}</pre>
<div class="labels"><div><span class="muted">Claude</span> <b>{c["intent"]}</b> · bulk {c["bulk"]}<br><span class="reason">{html.escape(c.get("reason",""))}</span></div>
<div><span class="muted">Clef</span> <b>{k["intent"]}</b></div></div>
<div class="act"><button class="agree">Agree with Claude</button> <select class="pick">{opts}</select>
<button class="set">Use this intent</button> <span class="state"></span></div></article>'''

cards = "\n".join(card(i + 1, *r[1:]) for i, r in enumerate(rows))
page = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gold label review</title><style>
:root{{--bg:#fafaf9;--fg:#1c1917;--card:#fff;--muted:#78716c;--line:#e7e5e4;--dis:#b91c1c;--ok:#15803d}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1c1917;--fg:#f5f5f4;--card:#292524;--muted:#a8a29e;--line:#44403c;--dis:#f87171;--ok:#4ade80}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:900px;margin:auto}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:14px 0}}
.card.done{{opacity:.55}} pre{{white-space:pre-wrap;word-break:break-word;margin:6px 0;font:13px/1.4 ui-monospace,monospace}}
.body{{max-height:260px;overflow:auto;border-top:1px solid var(--line);padding-top:6px}}
.muted{{color:var(--muted);font-size:13px}} .tag{{font-size:12px;padding:1px 6px;border-radius:6px;border:1px solid var(--line)}}
.dis{{color:var(--dis);border-color:var(--dis)}} .c-low{{color:var(--dis)}} .reason{{font-size:13px;color:var(--muted)}}
.labels{{display:flex;gap:24px;flex-wrap:wrap;margin:8px 0}} .act{{display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
button,select{{font:inherit;padding:5px 10px;border-radius:7px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}}
.state{{color:var(--ok);font-size:13px}} .top{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:1}}
</style></head><body>
<div class="top"><b>Gold label review</b> · {len(rows)} emails, {n_dis} where Claude and Clef disagree (shown first){f", {len(missing)} not labelled yet" if missing else ""}
· <span id="count"></span> <button id="export">Export my answers</button></div>
{cards}
<script>
const KEY="gold-review-v1";let st={{}};try{{st=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(st))}}catch(e){{}};paint()}}
function paint(){{document.querySelectorAll(".card").forEach(c=>{{const a=st[c.dataset.id];c.classList.toggle("done",!!a);
c.querySelector(".state").textContent=a?(a.agree?"agreed":"set to "+a.intent):""}});
document.getElementById("count").textContent=Object.keys(st).length+" checked"}}
document.querySelectorAll(".card").forEach(c=>{{c.querySelector(".agree").onclick=()=>{{st[c.dataset.id]={{agree:true,intent:c.dataset.claude}};save()}};
c.querySelector(".set").onclick=()=>{{const v=c.querySelector(".pick").value;st[c.dataset.id]={{agree:v===c.dataset.claude,intent:v}};save()}}}});
document.getElementById("export").onclick=()=>{{const b=new Blob([JSON.stringify(st,null,1)],{{type:"application/json"}});
const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="gold_review_author.json";a.click()}};paint();
</script></body></html>'''
open(os.path.join(d, "review.html"), "w").write(page)
print(f"{len(rows)} cards, {n_dis} disagree with Clef, {len(missing)} not labelled yet -> {os.path.join(d, 'review.html')}")
