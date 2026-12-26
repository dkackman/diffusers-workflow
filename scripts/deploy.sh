#!/usr/bin/env bash
# Deploy a branch of diffusers-workflow to this box and restart dw.serve.
#
#   scripts/deploy.sh [branch] [--force]
#
# Run ON the server box (lem), from anywhere:
#   ssh lem '~/diffusers-workflow/scripts/deploy.sh develop'
#
# What it does, in order, stopping at the first failure:
#   1. fetch; check out <branch> (default: the current branch); fast-forward
#      pull. A dirty checkout or a non-fast-forward is an error, never a
#      reset - a deploy must not lose anything. When the pull changed this
#      script, the new version is exec'd to do the rest.
#   2. reinstall only when pyproject.toml differs from the one last installed
#      successfully (recorded in venv/, so an install that failed is retried
#      on the next run rather than skipped because the pull already landed),
#      in install.sh's order: diffusers from git, `pip install -e .`, then a
#      plain `pip install diffusers` for any dependency the new commit adds;
#      `npm run build` in ui/ (after `npm ci` if package-lock.json changed)
#      only when the pull touched ui/. A checkout serves the SPA from
#      ui/dist, which is gitignored, so without this a UI change is pulled
#      but never shown.
#   3. refuse to restart while a job is running (health says current_job),
#      unless --force. Agent cycles are serialized, so in practice the only
#      running job is the caller's own.
#   4. restart. With the systemd user unit installed (scripts/dw-serve.service)
#      that is `systemctl --user restart dw-serve` and the log is the journal.
#      With a launchd daemon loaded (macOS, DW_LAUNCHD_LABEL): SIGTERM the
#      running dw.serve and let launchd's KeepAlive start the new one - no
#      second copy, which would race launchd's for the port and leave the
#      loser crash-looping every few seconds. The daemon's plist owns the
#      arguments, the log and the environment then, not this script: when the
#      wait cap it serves is not the one here, the deploy says so and which
#      plist to edit (check_wait_cap.sh, #2232). Otherwise: SIGTERM the running dw.serve (never SIGKILL; a stuck one is
#      a bug to report, so after 30 s this fails loudly instead of
#      escalating), then start the new server as its own window of the
#      `dw-serve` screen session (created if absent), stdout+stderr appended
#      to ~/dw-serve.log.
#   5. poll /api/health until it answers ok (up to 120 s), then print the
#      deployed commit and the server's reported version.
#
# Environment overrides, all optional:
#   DW_DIR (checkout, default ~/diffusers-workflow), DW_TOKEN (default xyz),
#   DW_PORT (8765), DW_WORKSPACE (~/diffusers-workspace), DW_HOST (0.0.0.0),
#   DW_MCP_MAX_WAIT_SECONDS (600, the per-call wait_for_job cap),
#   DW_NODE_BIN (the directory holding npm, when it is not on a
#   non-interactive PATH and not in one of the places find_npm looks),
#   DW_LAUNCHD_LABEL (com.local.dw, the system launchd daemon that may
#   supervise dw.serve on macOS).
set -euo pipefail

DW_DIR="${DW_DIR:-$HOME/diffusers-workflow}"
DW_TOKEN="${DW_TOKEN:-xyz}"
DW_PORT="${DW_PORT:-8765}"
DW_HOST="${DW_HOST:-0.0.0.0}"
DW_WORKSPACE="${DW_WORKSPACE:-$HOME/diffusers-workspace}"
# One MCP wait_for_job call may block this long (dw_mcp/diagnose.py; the code
# default is 55). #377: one call covers a long render. #2061: 600 is what the
# MCP transport survived; a 1500 s wait dropped the connection.
DW_MCP_MAX_WAIT_SECONDS="${DW_MCP_MAX_WAIT_SECONDS:-600}"
LOG="$HOME/dw-serve.log"
DW_LAUNCHD_LABEL="${DW_LAUNCHD_LABEL:-com.local.dw}"
SCREEN_SESSION="dw-serve"
HEALTH="http://localhost:$DW_PORT/api/health"

branch=""
force=0
for a in "$@"; do
  case "$a" in
    --force) force=1 ;;
    -*) echo "deploy: unknown flag $a" >&2; exit 2 ;;
    *) branch="$a" ;;
  esac
done

ts() { date '+%H:%M:%S'; }
say() { echo "[deploy $(ts)] $*"; }
health() { curl -s -m 5 -H "Authorization: Bearer $DW_TOKEN" "$HEALTH" 2>/dev/null; }
# Two questions, two answers. Which server to stop is whatever listens on
# DW_PORT: matching the command line missed it on macOS, where Homebrew's
# interpreter shows up in ps as .../MacOS/Python (capital P), and a broader
# match would stop every dw.serve on the machine rather than the one on this
# port. Whether the new server is still starting is its process: dw.serve
# imports torch for seconds before it binds, so an empty port means nothing
# then. Stopping waits on the pids it signalled, since uvicorn closes its
# socket early in a graceful shutdown while the process still holds memory.
listener_pids() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -ti "tcp:$DW_PORT" -sTCP:LISTEN 2>/dev/null || true
  else
    pgrep -if 'python[0-9.]* -m dw\.serve' || true
  fi
}
server_running() { pgrep -if 'python[0-9.]* -m dw\.serve' >/dev/null; }
any_alive() { local p; for p in "$@"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
# launchctl print reads a system daemon's state without root
launchd_loaded() {
  [ "$(uname -s)" = Darwin ] && launchctl print "system/$DW_LAUNCHD_LABEL" >/dev/null 2>&1
}
# The daemon's own stdout path, so a failed start points at the right log
launchd_log() {
  launchctl print "system/$DW_LAUNCHD_LABEL" 2>/dev/null \
    | sed -n 's/^[[:space:]]*stdout path = //p' | head -n 1
}

# SIGTERM whatever listens on DW_PORT and wait for it to exit
stop_server() {
  local pids
  pids="$(listener_pids)"
  if [ -z "$pids" ]; then
    say "no dw.serve running"
    return 0
  fi
  say "stopping dw.serve (pid $pids)"
  # shellcheck disable=SC2086  # one word per pid
  kill -TERM $pids
  for _ in $(seq 1 30); do
    # shellcheck disable=SC2086
    any_alive $pids || break
    sleep 1
  done
  # shellcheck disable=SC2086
  if any_alive $pids; then
    say "dw.serve did not exit within 30 s of SIGTERM (pid $pids); not escalating - report this"; exit 1
  fi
}

# `ssh lem deploy.sh` runs a non-interactive shell, and a per-user node
# install is usually put on PATH by ~/.bashrc *after* its "not interactive,
# stop here" guard - so npm that works at a prompt is missing here. Look in
# the usual per-user places rather than depend on the caller's shell
find_npm() {
  command -v npm >/dev/null 2>&1 && return 0
  local dir
  for dir in "${DW_NODE_BIN:-}" "$HOME/.local/node/bin" "$HOME/.volta/bin" \
             "$HOME/.local/share/fnm/aliases/default/bin" "$HOME/.local/bin" /usr/local/bin; do
    if [ -n "$dir" ] && [ -x "$dir/npm" ]; then
      PATH="$dir:$PATH"; export PATH
      say "npm not on PATH; using $dir"
      return 0
    fi
  done
  # nvm is a shell function, not a directory on PATH
  if [ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]; then
    # shellcheck disable=SC1091
    . "${NVM_DIR:-$HOME/.nvm}/nvm.sh" >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 \
      && { say "npm from nvm: $(command -v npm)"; return 0; }
  fi
  say "npm not found (PATH=$PATH); set DW_NODE_BIN to the directory holding npm"
  exit 1
}

cd "$DW_DIR"
[ -z "$branch" ] && branch="$(git branch --show-current)"

# 1. checkout + fast-forward
if [ -n "$(git status --porcelain)" ]; then
  say "checkout is dirty; refusing to deploy over uncommitted changes:"; git status --short; exit 1
fi
say "fetching origin"
git fetch -q origin
# A re-run of a newer copy of this script (below) carries the commit the
# first run started from, so it still sees everything the pull changed
before="${DW_DEPLOY_BEFORE:-$(git rev-parse HEAD)}"
git checkout -q "$branch"
git pull -q --ff-only origin "$branch"
after="$(git rev-parse HEAD)"
say "on $branch at $(git rev-parse --short "$after") (was $(git rev-parse --short "$before"))"

# The running copy of this script is the one from before the pull. When the
# pull changed it, hand the rest of the deploy to the new one - otherwise a
# fix here only takes effect on the deploy after the one that brings it
if [ -z "${DW_DEPLOY_BEFORE:-}" ] && [ "$before" != "$after" ] \
  && git diff --name-only "$before" "$after" | grep -qx 'scripts/deploy.sh'; then
  say "scripts/deploy.sh changed; continuing with the new version"
  DW_DEPLOY_BEFORE="$before" exec "$DW_DIR/scripts/deploy.sh" "$@"
fi

# 2. deps and the UI bundle, only when they changed
changed=""
[ "$before" = "$after" ] || changed="$(git diff --name-only "$before" "$after")"
# What was last installed, not what the pull changed: a failed install used
# to leave the new pyproject.toml checked out, and the next run then saw
# nothing to do and restarted onto the old packages. Diffusers is refreshed
# from git first, as install.sh and dw/server/updater.py do: a git build is
# taken as fixed by the resolver, and an older one's own pins (a
# huggingface-hub cap, say) can make the new floors unsatisfiable
INSTALLED_MARK="venv/.dw-installed-pyproject"
wanted="$(git hash-object pyproject.toml)"
if [ "$(cat "$INSTALLED_MARK" 2>/dev/null)" != "$wanted" ]; then
  say "pyproject.toml differs from the installed one; reinstalling"
  venv/bin/pip install -q --force-reinstall --no-deps git+https://github.com/huggingface/diffusers
  venv/bin/pip install -q -e .
  venv/bin/pip install -q diffusers
  echo "$wanted" > "$INSTALLED_MARK"
fi
if echo "$changed" | grep -q '^ui/' || [ ! -d ui/dist ]; then
  find_npm
  if echo "$changed" | grep -qx 'ui/package-lock.json' || [ ! -d ui/node_modules ]; then
    say "ui/package-lock.json changed; npm ci"
    (cd ui && npm ci --silent --no-audit --no-fund)
  fi
  say "ui/ changed; building the SPA"
  (cd ui && npm run build --silent)
fi

# 3. don't yank a running job
h="$(health || true)"
if [ -n "$h" ] && echo "$h" | grep -q '"current_job":"' && [ "$force" -ne 1 ]; then
  say "a job is running ($(echo "$h" | grep -o '"current_job":"[^"]*"')); waiting up to 5 min for it, or pass --force"
  for _ in $(seq 1 60); do
    sleep 5
    h="$(health || true)"
    echo "$h" | grep -q '"current_job":"' || break
  done
  echo "$h" | grep -q '"current_job":"' && { say "still running; not restarting"; exit 1; }
fi

# 4. restart - systemd unit when installed, screen otherwise
under_launchd=0
if systemctl --user cat dw-serve >/dev/null 2>&1; then
  # The installed unit is a copy made at install time, so a cap changed in the
  # repo's unit never reaches it (#2061). A drop-in carries the wait cap.
  dropin_dir="$HOME/.config/systemd/user/dw-serve.service.d"
  mkdir -p "$dropin_dir"
  printf '[Service]\nEnvironment=DW_MCP_MAX_WAIT_SECONDS=%s\n' "$DW_MCP_MAX_WAIT_SECONDS" > "$dropin_dir/wait-cap.conf"
  systemctl --user daemon-reload
  say "restarting via systemd user unit dw-serve"
  systemctl --user restart dw-serve
  LOG_HINT="journalctl --user -u dw-serve -n 200"
  tail_log() { journalctl --user -u dw-serve -n 20 --no-pager; }
elif launchd_loaded; then
  under_launchd=1
  LOG_HINT="$(launchd_log)"; LOG_HINT="${LOG_HINT:-$LOG}"
  tail_log() { tail -n 20 "$LOG_HINT"; }
  say "restarting via launchd daemon system/$DW_LAUNCHD_LABEL (KeepAlive starts the new one)"
  stop_server
  # launchd respawns at once, or after its throttle interval (10 s default)
  # for a job that ran briefly; the health loop below expects a process
  for _ in $(seq 1 30); do
    server_running && break
    sleep 1
  done
  server_running || { say "launchd did not start dw.serve within 30 s of the stop; check: launchctl print system/$DW_LAUNCHD_LABEL"; exit 1; }
else
LOG_HINT="$LOG"
tail_log() { tail -n 20 "$LOG"; }
stop_server

# start the new one in its own screen window
cmd="cd $DW_DIR && source venv/bin/activate && DW_MCP_MAX_WAIT_SECONDS=$DW_MCP_MAX_WAIT_SECONDS exec python -m dw.serve --host $DW_HOST --port $DW_PORT --mcp --token $DW_TOKEN --workspace $DW_WORKSPACE --examples-dir $DW_DIR/workflows >> $LOG 2>&1"
if screen -ls | grep -q "\.${SCREEN_SESSION}[[:space:]]"; then
  screen -S "$SCREEN_SESSION" -X screen -t serve bash -c "$cmd"
else
  screen -dmS "$SCREEN_SESSION" -t serve bash -c "$cmd"
fi
say "started; log: $LOG"
fi

# 5. wait for health
# A restart has a window where the old process is gone and the new one is not
# yet found (the old one can take ~5 s to stop), so a missing process counts
# only after it stays missing for GONE_GRACE seconds, or at once if systemd
# reports the unit failed.
GONE_GRACE=30
gone=0
for i in $(seq 1 120); do
  h="$(health || true)"
  if echo "$h" | grep -q '"status":"ok"'; then
    say "healthy after ${i}s: $(echo "$h" | grep -o '"version":"[^"]*"') mcp=$(echo "$h" | grep -o '"mcp":[a-z]*' | cut -d: -f2)"
    say "deployed $branch @ $(git rev-parse --short HEAD)"
    # last, so a cap that could not be applied is the line left on screen
    if [ "$under_launchd" -eq 1 ]; then
      "$DW_DIR/scripts/check_wait_cap.sh" "$DW_LAUNCHD_LABEL" "$DW_MCP_MAX_WAIT_SECONDS" || true
    fi
    exit 0
  fi
  if server_running; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge "$GONE_GRACE" ] || systemctl --user is-failed --quiet dw-serve 2>/dev/null; then
      say "dw.serve exited during startup; last log lines ($LOG_HINT):"; tail_log; exit 1
    fi
  fi
  sleep 1
done
say "no healthy answer within 120 s; last log lines ($LOG_HINT):"; tail_log; exit 1
