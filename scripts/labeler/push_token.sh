#!/usr/bin/env bash
# Keep the VM's Clef token fresh during a labelling run.
#
# The wrangler login is an OAuth token that lasts about an hour. Every few minutes this asks
# wrangler to refresh it (whoami refreshes an expired token), and when it has changed, writes it to
# ~/.cf/clef_token on the VM (mode 600) through ssh's stdin. The labeler re-reads that file whenever
# a call comes back 401. The token is never printed, logged or put on a command line.
#
#   scripts/labeler/push_token.sh            # loop until killed
#   scripts/labeler/push_token.sh --once
set -euo pipefail
# Settings: WRANGLER_PROFILE (a wrangler-profile name, or empty for plain wrangler), CLEF_VM, CLEF_PROJECT, CLEF_ZONE.
PROFILE="${WRANGLER_PROFILE:-}"
CFG="${WRANGLER_CONFIG:-$HOME/.config/wrangler-profiles/$PROFILE/.wrangler/config/default.toml}"
[ -n "$PROFILE" ] || CFG="${WRANGLER_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/.wrangler/config/default.toml}"
VM=("${CLEF_VM:?set CLEF_VM}" --project "${CLEF_PROJECT:?set CLEF_PROJECT}" --zone "${CLEF_ZONE:?set CLEF_ZONE}")
last=""
while true; do
	if [ -n "$PROFILE" ]; then W=(wrangler-profile "$PROFILE"); else W=(wrangler); fi
	timeout 90 "${W[@]}" whoami >/dev/null 2>&1 || echo "$(date -u +%T) whoami failed" >&2
	tok=$(python3 -c "import tomllib,sys;print(tomllib.load(open(sys.argv[1],'rb'))['oauth_token'])" "$CFG")
	sum=$(printf %s "$tok" | sha256sum | cut -c1-12)
	if [ "$sum" != "$last" ]; then
		printf %s "$tok" | timeout 90 gcloud compute ssh "${VM[@]}" --command \
			'umask 077; mkdir -p ~/.cf; cat > ~/.cf/clef_token.tmp && mv ~/.cf/clef_token.tmp ~/.cf/clef_token' >/dev/null 2>&1 \
			&& { last=$sum; echo "$(date -u +%T) token pushed (${#tok} chars)"; } \
			|| echo "$(date -u +%T) push failed" >&2
	fi
	unset tok
	[ "${1:-}" = "--once" ] && break
	sleep 120
done
