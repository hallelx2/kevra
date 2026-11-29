"""Export a whole Gmail mailbox as raw RFC 822 messages plus Gmail's metadata.

    python export_gmail.py <creds.json> <out_dir>

creds.json holds client_id, client_secret and refresh_token (from `gws auth export --unmasked`).
Writes <out_dir>/ids.txt and <out_dir>/messages-NNN.jsonl.gz, one JSON object per message:
    id, threadId, labelIds, internalDate, sizeEstimate, historyId, raw (base64url RFC 822).
Spam and Trash are included. Re-running skips messages already written, so a stopped export resumes.
No hashing happens here: the raw mail stays as it is, and hashing is done at feature extraction.
"""
import gzip
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://gmail.googleapis.com/gmail/v1/users/me"
WORKERS = 16
SHARD = 5000


class Token:
    def __init__(self, path):
        self.c = json.load(open(path))
        self.lock = threading.Lock()
        self.value, self.expires = None, 0

    def get(self):
        with self.lock:
            if time.time() > self.expires - 120:
                body = urllib.parse.urlencode({
                    "client_id": self.c["client_id"], "client_secret": self.c["client_secret"],
                    "refresh_token": self.c["refresh_token"], "grant_type": "refresh_token"}).encode()
                r = json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", body, timeout=60))
                self.value, self.expires = r["access_token"], time.time() + r["expires_in"]
            return self.value


def call(tok, url):
    for attempt in range(8):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok.get()}"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None  # deleted between listing and fetching
            if e.code in (401,):
                tok.expires = 0
            elif e.code not in (403, 429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(60, 2 ** attempt) + random.random())
    raise RuntimeError(f"gave up on {url}")


def list_ids(tok, out):
    path = f"{out}/ids.txt"
    if os.path.exists(path):
        return open(path).read().split()
    ids, page = [], None
    while True:
        q = {"maxResults": 500, "includeSpamTrash": "true"}
        if page:
            q["pageToken"] = page
        r = call(tok, f"{API}/messages?{urllib.parse.urlencode(q)}")
        ids += [m["id"] for m in r.get("messages", [])]
        page = r.get("nextPageToken")
        if not page:
            break
    open(path, "w").write("\n".join(ids))
    return ids


def done_ids(out):
    seen = set()
    for f in sorted(os.listdir(out)):
        if f.startswith("messages-") and f.endswith(".jsonl.gz"):
            try:
                with gzip.open(f"{out}/{f}", "rt") as fh:
                    for line in fh:
                        seen.add(json.loads(line)["id"])
            except (EOFError, OSError, json.JSONDecodeError):
                pass  # a shard cut off mid-write: its complete lines were kept above
    return seen


def main():
    creds, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    tok = Token(creds)
    profile = call(tok, f"{API}/profile")
    json.dump(call(tok, f"{API}/labels"), open(f"{out}/labels.json", "w"))
    ids = list_ids(tok, out)
    seen = done_ids(out)
    todo = [i for i in ids if i not in seen]
    print(f"{profile['emailAddress'][:3]}… total {len(ids)}, done {len(seen)}, to fetch {len(todo)}", flush=True)
    shard_no = len([f for f in os.listdir(out) if f.startswith("messages-")])
    lock = threading.Lock()
    state = {"fh": None, "n": 0, "shard": shard_no, "written": 0, "t": time.time()}

    def write(rec):
        with lock:
            if state["fh"] is None or state["n"] >= SHARD:
                if state["fh"]:
                    state["fh"].close()
                state["fh"] = gzip.open(f"{out}/messages-{state['shard']:03d}.jsonl.gz", "wt")
                state["shard"] += 1
                state["n"] = 0
            state["fh"].write(json.dumps(rec) + "\n")
            state["n"] += 1
            state["written"] += 1
            if state["written"] % 2000 == 0:
                rate = state["written"] / (time.time() - state["t"])
                print(f"  {state['written']}/{len(todo)}  {rate:.1f}/s", flush=True)

    def fetch(mid):
        m = call(tok, f"{API}/messages/{mid}?format=raw")
        if m:
            write({k: m.get(k) for k in ("id", "threadId", "labelIds", "internalDate", "sizeEstimate", "historyId", "raw")})

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(fetch, todo))
    if state["fh"]:
        state["fh"].close()
    print(f"done: wrote {state['written']} in {time.time() - state['t']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
