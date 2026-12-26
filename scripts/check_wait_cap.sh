#!/usr/bin/env bash
# Say when a launchd daemon serves a different wait cap than the one wanted.
#
#   scripts/check_wait_cap.sh <launchd label> <wanted seconds>
#
# Run after restarting a launchd-supervised dw.serve. The plist in
# /Library/LaunchDaemons is root's, so the daemon's environment cannot be
# changed from here (#2232); this can only say what to change. Only reads, and
# never exits non-zero.
set -euo pipefail

label="$1"
wanted="$2"

state="$(launchctl print "system/$label" 2>/dev/null)" || {
  echo "[deploy] WARNING: cannot read system/$label; wait cap not checked (wanted $wanted s)"
  exit 0
}
served="$(printf '%s\n' "$state" \
  | sed -n 's/^[[:space:]]*DW_MCP_MAX_WAIT_SECONDS => //p' | head -n 1)"
[ "$served" = "$wanted" ] && exit 0
plist="$(printf '%s\n' "$state" | sed -n 's/^[[:space:]]*path = //p' | head -n 1)"
plist="${plist:-/Library/LaunchDaemons/$label.plist}"

echo "[deploy] WARNING: the MCP wait cap was not applied."
echo "[deploy]   served: ${served:-not set in the daemon (it comes from .env in the checkout, else 55 s)}"
echo "[deploy]   wanted: $wanted"
echo "[deploy]   Set DW_MCP_MAX_WAIT_SECONDS to $wanted under EnvironmentVariables in $plist, then reload it:"
echo "[deploy]   sudo launchctl bootout system/$label && sudo launchctl bootstrap system $plist"
