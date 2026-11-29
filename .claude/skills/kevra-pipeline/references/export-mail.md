# Exporting a mailbox with the gws fork

The export uses [hallelx2/gws-cli](https://github.com/hallelx2/gws-cli), a fork of the Google Workspace CLI, branch `hallelx2-main`. Upstream `gws` works for one account. The fork matters once there are several, and its `FORK.md` lists every difference with its upstream pull request.

## Why the fork

- **Named profiles.** `gws --profile <name> …` keeps each account's encrypted credentials and token cache in `~/.config/gws/profiles/<name>/`, and `gws auth profiles` lists them. Upstream needs a separate config directory and wrapper script per account.
- **Token cache tied to the credential.** After a new login with new scopes, upstream keeps serving the old access token for up to an hour (`403 insufficient authentication scopes`). The fork clears the cache on login and fingerprints each cached token with the credential that minted it, so the export sees the scopes just granted.
- **Gmail `+read` and `+code`.** Useful around the export: `gws gmail +read '<query>' --limit 3` to look at what a query matches, `gws gmail +code` to pull a sign-in code into a variable.

## Steps

1. Build or install the fork, and give it an OAuth client in a Google Cloud project with the Gmail API enabled (`gws auth setup`, or a `client_secret.json`).
2. Sign each account in as a profile with read-only Gmail scope:
   ```bash
   gws --profile default auth login -s gmail
   gws --profile work auth login -s gmail
   gws auth profiles            # each one signed_in: true
   ```
3. Export each profile's credentials straight onto the data machine, through stdin, so the refresh token never sits on the laptop's disk or in a terminal:
   ```bash
   gws --profile work auth export --unmasked | ssh data-machine 'umask 077; mkdir -p ~/.gmailcreds; cat > ~/.gmailcreds/work.json'
   ```
   The file holds `client_id`, `client_secret` and `refresh_token`, which is what `scripts/export_gmail.py` reads.
4. On the data machine, one export per profile, each into a folder named after the profile:
   ```bash
   python scripts/export_gmail.py ~/.gmailcreds/work.json ~/data/gmail/work
   ```
   It lists every message id, Spam and Trash included, into `ids.txt`, then fetches the raw RFC 822 message and Gmail's labels sixteen at a time into `messages-NNN.jsonl.gz` shards of 5,000. It retries rate limits and server errors with backoff, refreshes the access token itself, and a rerun skips what is already written.
5. Map profile names to row aliases so account names stay off the rows: `export MAILROW_GMAIL_ALIAS=work=gmail_b`. The `default` profile is `gmail_a`.

Nothing is hashed at export. The raw mail stays as it is on the data machine, and hashing happens in the parser.

## When the mailbox is done with

Delete `~/.gmailcreds/*.json` from the data machine once the export and any re-exports are finished. The refresh token keeps working until it is revoked in the Google account's security settings, so revoke it too if the data machine is shared or going away.
