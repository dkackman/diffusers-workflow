# MCP Server

A stdio [MCP](https://modelcontextprotocol.io) server that lets an MCP client
(Claude Code first) author, validate, save, run and diagnose workflows without
shell access or a repo checkout. It is the third way to drive the engine,
beside `dw.run` and `dw.serve`.

`dw_mcp/` is an HTTP client of a **running** `dw.serve`. It holds no job state
and no GPU worker; every tool call is a REST request against the server
described in [Server & Web UI](SERVER.md). If `dw.serve` is not running, every
tool fails with a message telling you to start it.

## Install and run

On an installed copy ([INSTALL.md](INSTALL.md)) there is nothing to do here:
the one-liner installs `dw-mcp`, `dw setup` runs the engine as a service and
registers `dw-mcp` with Claude, and the rest of this section is reference. From
a checkout:

```bash
pip install -e ".[server,mcp]"
dw-serve          # the engine; leave it running
```

You do not start `dw-mcp` yourself: the MCP client launches it on demand, so
the client needs a command it can find (see below). `dw-mcp` (or
`python -m dw_mcp`) speaks MCP over stdio. Flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--url` | `$DW_MCP_URL`, else `http://127.0.0.1:8765` | Base URL of the running `dw.serve` |
| `--token` | `$DW_API_TOKEN`, else none | Bearer token, when `dw.serve` was started with `--token` / `DW_API_TOKEN`. The same variable configures both ends |
| `--workspace` | `$DW_MCP_WORKSPACE`, else the server's default | Which of the server's workspaces the session works in. A *name* on the server, not a local directory (`DW_WORKSPACE` means something else to the engine). `use_workspace` switches it mid-session |
| `--timeout` | `30` | Seconds to wait on any one API request |
| `--no-probe` | off | Skip the startup `GET /api/health` that confirms the server is reachable and the token is accepted |
| `--notes-channel` | off | Serve no tools: be [the notes channel](#the-notes-channel), which tells an open Claude Code session when the user saves a note for the agent. It watches every workspace unless `--workspace` is given |
| `--interval` | `10` | With `--notes-channel`: seconds between reads of the request list, at least 2 |

A non-loopback `--url` with no token makes `dw-mcp` exit 2. The startup probe
reports a wrong URL or token once, instead of as a 401 on every tool call; it
is fatal for a remote URL and only a warning for a loopback one, where it
usually means `dw.serve` is not up yet. The notes channel never exits on a
failed probe; it retries. [REMOTE.md](REMOTE.md) covers the
remote setup end to end.

The `dw` plugin carries the composition skills and the `dw` tool server, and
`dw setup` installs it in Claude Code. By hand, add it with
`/plugin marketplace add dkackman/diffusers-workflow` then
`/plugin install dw@diffusers-workflow`. Its skills are one per model family (MiniMax
H3, MiniMax Music 3, LTX-2.5, Kandinsky 6, FLUX 3 Klein, MiniMax-H3-Image) plus cross-cutting
skills for scripts, series, cinematography and storyboards. See
`plugins/dw/README.md`, which also gives the optional
`npx skills add` lines for MiniMax's own prompt skills. Every tool works
without the plugin. To update it, run `/plugin marketplace update
diffusers-workflow`, `/plugin uninstall dw@diffusers-workflow` and
`/plugin install dw@diffusers-workflow`, then `/reload-plugins`.
A machine that reaches dw only over HTTP installs `dw-remote` instead: the
same skills, no tool server, paired with an HTTP `dw` registration
([REMOTE.md](REMOTE.md#the-skills-dw-remote)).
`get_server_info`'s `plugin` block carries the update commands for both
plugins, each pair under the name it applies to, and
`current_from`, the oldest plugin release that counts as current; each skill
states the release it was written for, so a session with an older or
unversioned skill says once that the plugin is out of date.

### Use the absolute path to `dw-mcp`

**This is the setup detail that most often goes wrong.** Installed the way
`install.sh` does it, `dw-mcp` lives in the project's virtualenv and is on
`PATH` only while that venv is active. An MCP client is usually launched
without the venv, so a bare `dw-mcp` fails to spawn:

```
Failed to reconnect to dw: ENOENT
```

Registering from an activated terminal hides the problem until a session
starts somewhere else. Register the venv's absolute path instead; a console
script has its interpreter in its shebang, so it runs with no venv active:

```bash
echo "$(pwd)/venv/bin/dw-mcp"    # the value to register
```

## Clients

Which registration each Claude surface uses:

| Surface | Tools from | Set up by |
| --- | --- | --- |
| Claude Code | the plugin's `dw` server, which launches `~/.local/share/diffusers-workflow/bin/dw-mcp` (a shim `dw setup` writes to the `dw-mcp` beside the `dw` that ran it; Cowork starts the same shim) | `dw setup`, or [by hand](#claude-code) |
| Cowork | the plugin's `dw` server, from the plugin installed on your claude.ai account | adding the plugin in Claude Desktop ([INSTALL.md](INSTALL.md#which-claude-uses-what)) |
| Claude Desktop chat | `mcpServers.dw` in `claude_desktop_config.json`; Desktop chat ignores a plugin's server | `dw setup`, or [by hand](#claude-desktop) |
| Claude Code, no local install (a laptop on a remote box) | an HTTP `dw` registration to the box's `/mcp`; the skills from the `dw-remote` plugin, which has no server | by hand ([REMOTE.md](REMOTE.md#claude-code-no-local-install)) |
| Claude Desktop, double-click | the `dw-mcp-<version>.mcpb` bundle attached to each release (also listed in the MCP Registry as `io.github.dkackman/dw`, once the maintainer switches publishing on) | opening the file |
| Cursor | `mcpServers.dw` in `~/.cursor/mcp.json` (`"type": "stdio"`); no plugin, so ask the agent to read `get_guide("agent-rules")` first | `dw setup` when `~/.cursor` exists (macOS, Linux), or [by hand](#cursor-and-gemini-cli) |
| Gemini CLI | `mcpServers.dw` in `~/.gemini/settings.json`; no plugin, as for Cursor | `dw setup` when `~/.gemini` exists (macOS, Linux), or [by hand](#cursor-and-gemini-cli) |
| Codex CLI | `[mcp_servers.dw]` in `$CODEX_HOME/config.toml`, else `~/.codex/config.toml`; no plugin, as for Cursor | `dw setup` when that directory exists (every OS), or [by hand](#codex-cli) |
| Any other MCP host | `dw-mcp` over stdio, or `dw.serve --mcp` over HTTP | its own config ([below](#client-configuration)) |

The bundle is `dw_mcp` alone, run with `uv run --frozen` from the lock made at
release, with the server URL (default `http://127.0.0.1:8765`) and an optional
token as its settings. Claude Code does not run it. Whether Desktop honours the
lock depends on it running the manifest's launch command, which is unverified.

The plugin's server needs the shim. On a machine that has the plugin but never
ran `dw setup` (a checkout, or a laptop that uses a remote box) it fails to
start; [INSTALL.md](INSTALL.md#the-plugin-without-dw-setup) gives the ways
out. A laptop installs `dw-remote` instead of `dw`.

Claude Code with the `dw` plugin is the tested path. Any MCP client gets every
tool and every served guide. A no-plugin Claude Sonnet session
(`bench/records/drill.md`) found, ran and checked catalog work from those
alone, but broke the family rules the skills carry: FLUX 3 Klein's prompt
routing, H3's Context-IR, dialogue settings, line sizing, verbatim voices and
staging. Those rules are served as get_guide("agent-rules") for a client
without the plugin. Composing to them is supported only in Claude Code with
the dw plugin. Other MCP clients and models are untested.

## Client configuration

### Remote server, no local install

If `dw.serve` runs on another machine with `--mcp` (see [REMOTE.md](REMOTE.md)),
Claude Code connects to it directly and nothing from this repository is
installed on the client:

    claude mcp add --transport http dw http://<box>:8765/mcp \
      --header "Authorization: Bearer <token>"

Generated files under `/outputs`, `/inputs` and `/exports` need no token;
step 7 of [The loop](WORKFLOW_GUIDE.md#the-loop) fetches them. The
stdio setup below is for a machine with its own `dw` install, and also works
against a remote `--url` with `--token`.

### Claude Code

`dw setup` does this: it installs the plugin, whose `dw` server is the tool
registration, and adds the [notes channel](#the-notes-channel). From a checkout,
`venv/bin/dw setup --no-service --no-desktop`. The rest of this section is the
manual route, for a host without the plugin or a server elsewhere. Beside the
plugin, a hand-added `dw` duplicates its tools; setup reports one and never
removes it.

From the project directory:

```bash
claude mcp add dw -- "$(pwd)/venv/bin/dw-mcp"
claude mcp add dw -- "$(pwd)/venv/bin/dw-mcp" --url http://127.0.0.1:8791   # subprocess flags go after --
```

Pick the scope with `-s`:

| Scope | Stored in | Use when |
| --- | --- | --- |
| `local` (default) | `~/.claude.json`, keyed to this project | Just you, just this checkout |
| `user` | `~/.claude.json`, global | Every project. The absolute path makes this work |
| `project` | `.mcp.json`, **committed to the repo** | Every clone gets it. An absolute path is machine-specific and will not port |

The same registration as a hand-written `.mcp.json`:

```json
{
  "mcpServers": {
    "dw": {
      "command": "/absolute/path/to/venv/bin/dw-mcp",
      "args": ["--url", "http://127.0.0.1:8765"]
    }
  }
}
```

**A running session does not pick up a registration change**; start a new one.

### Claude Desktop

`dw setup` does this on macOS and Windows: it merges the entry below into
`claude_desktop_config.json`, backing the file up first
([INSTALL.md](INSTALL.md#what-setup-writes)). By hand,
`claude_desktop_config.json` takes the same shape. The absolute path matters
more here, because a desktop app never inherits a shell's `PATH`:

```json
{
  "mcpServers": {
    "dw": {
      "command": "/absolute/path/to/venv/bin/dw-mcp",
      "args": []
    }
  }
}
```

In either config, an `"env"` object beside `"command"`/`"args"` can set
`DW_MCP_URL` instead of `--url`.

### Cursor and Gemini CLI

`dw setup` merges `mcpServers.dw` into Cursor's global `~/.cursor/mcp.json`
and Gemini CLI's user `~/.gemini/settings.json` when their directory exists,
backing an existing file up first; `--clients` picks which
([INSTALL.md](INSTALL.md#dw-setup)). Setup skips both on Windows, where
neither client's docs give the path: add the entry by hand there. Cursor's
entry carries `"type": "stdio"`, which its docs list for a stdio server;
Gemini's is the Claude Desktop shape above:

```json
{
  "mcpServers": {
    "dw": {
      "type": "stdio",
      "command": "/absolute/path/to/venv/bin/dw-mcp",
      "args": []
    }
  }
}
```

A config with comments (JSONC) is not parsed: setup refuses it, leaves it as
it is and prints this entry to paste. Neither client has the dw plugin, so its
skills' family rules do not reach the agent: ask it to read
`get_guide("agent-rules")` before composing (setup prints this reminder).

### Codex CLI

`dw setup` appends this block to Codex's config, `$CODEX_HOME/config.toml`, else
`~/.codex/config.toml`, when that directory exists; `--clients` picks it as for
the others ([INSTALL.md](INSTALL.md#dw-setup)). dw has no TOML writer, so setup
never rewrites the file: it keeps every existing byte, adds the block at the
end, and refuses (printing the block to paste) a file that does not parse or
that would not parse with the block added, such as one whose `mcp_servers` is
an inline table. A `[mcp_servers.dw]` table you wrote is reported and left
alone. `dw setup --uninstall` removes the block only while it is unchanged.

```toml
# added by dw setup
[mcp_servers.dw]
command = '/absolute/path/to/venv/bin/dw-mcp'
args = []
```

The path is a TOML literal string (single quotes), so a Windows path needs no
escaping. As for Cursor, there is no plugin: ask the agent to read
`get_guide("agent-rules")` before composing.

## Verify the setup

Run the three checks in order; each isolates a different failure. None costs
GPU time.

**1. The command launches without a venv.** This reproduces the environment
the client spawns it in, and catches ENOENT:

```bash
env -i PATH=/usr/bin:/bin HOME="$HOME" /path/to/venv/bin/dw-mcp --help
```

It prints usage and exits 0. If not, the path is wrong or the package is not
installed into that venv.

**2. The client sees the server.** In a new Claude Code session, `/mcp` lists
`dw` as connected (`claude mcp list` and `claude mcp get dw` from the shell).
"Connected" means only that the process launched, not that `dw.serve` is
reachable.

**3. The tools reach the engine.** With `dw-serve` running, ask for something
free, such as "list my diffusers workflows" (`list_workflows`) or "check the
diffusers-workflow server health" (`get_health`). "Cannot reach
diffusers-workflow at ..." means the engine is not running.

## The notes channel

When the user saves a **Note for the agent** on a request or one of its
items in the web UI ([WORKSPACES.md](WORKSPACES.md#requests)), nothing is
sent anywhere: the agent reads the note the next time it reads the plan. The
notes channel closes that gap for an open Claude Code session. It is a
second, small stdio process, `dw-mcp --notes-channel`, that watches the
server's requests and tells the session about each note as it is saved.

A note can carry references to the items, takes and files it is about, so the
event says which. This one was written from the request page and names two
items, one of them a take and a file:

    <channel source="dw-notes" kind="note" workspace="default" request="lighthouse-short" revision="12" note="n3" created="2026-11-21T13:02:11Z" items="shot3,shot5">
    Note from the user on request "lighthouse-short", saved 2026-11-21 13:02 UTC, about:
    - item "shot3" (Shot 3: lamp room), take 2 of 3 (job j_8f2c), file "lighthouse/run_41/final/shot3.mp4" (video)
    - item "shot5" (Shot 5: the keeper), not rendered yet

    lipsync drifts after 2s - reroll this one

    Read the request with get_request("lighthouse-short", workspace="default") and act on the note; say what you did in the "why" of your next set_request, naming the note id you answer ("n3: rerolled shot3 as take 3").
    </channel>

The first line says who, which request (and item, for a note written on an
item), when it was first saved and, once its text has been edited, `, edited`
and when. A note with no references ends that line with a colon and has no
list. Each reference is one line: the item and its title, then either "not
rendered yet", or the take (its place among the item's jobs, oldest first)
with its job id and, when it names one, the file as the gallery names it
(relative to the workspace's outputs, never a path on the server) and its
kind. A reference that has gone stale since the note was saved says so:
"(dropped from the plan)" (an item-only reference then drops "not rendered
yet"), "(no longer a take of this item)" when its job is no longer linked to
that item, or "(that job's run no longer exists)". A job still queued, or
running before its run opens, is not stale.

The tag's attributes are the event's `meta`: `kind` (`note`), `workspace`,
`request`, `revision`, `note` (the note's id, unique within the request),
`created` (when it was first saved), `item` (only for a note written on an
item) and `items` (the item keys its references name, comma separated, only
when it has any). Every value is a string.

A third kind, `review_due`, says a review hold has run out. When the agent
holds planned items for the user to look at ([WORKSPACES.md](WORKSPACES.md#requests),
*Review hold*), nothing on the server starts them at the deadline: the
channel announces them, once for each item and deadline, and the agent runs
what is still ready under the cost it quoted. The event lists the items
(`- shot3: Shot 3: lamp room (about 4 min)`) and tells the agent to run only
those still ready and without a newer note, and not to run one whose plan
changed or whose quote moved well off what the user was told: it clears the
hold and puts the new figure in the `why`, so the user runs it from the
request page or says yes in chat. Its `meta`
has `kind` (`review_due`), `workspace`, `request`, `revision`, `items` (the
due item keys, comma separated) and `until` (the earliest deadline among
them), all strings. A hold already on the item when the channel first read
the request is announced at its deadline with `stale` set to `1`; only a hold
set while the channel ran (including one on a request created since) is
announced fresh. So a channel that connects, or restarts, after a hold was
set announces it as stale, and the agent asks the user before spending.
If no session is listening at the deadline, nothing is announced and the items
wait. One poll can carry a stale event and a fresh one. An item held
behind a dependency is announced when the dependency finishes. A request
whose revision does not move still produces the event once its deadline
passes: the channel reads it again then.

Claude Desktop has no channels, so a Desktop agent sees a note when it next
reads the request.

It uses Claude Code [channels](https://code.claude.com/docs/en/channels-reference),
a **research preview**: the flag, the capability and the notification below
are Claude Code's and may change. It works only in an interactive session
that is left open. `claude -p` and the Agent SDK ignore channels, and a note
saved while no session is open waits as it always did.

### What it does

- **No tools.** The process declares the `claude/channel` capability and
  nothing else, so it adds nothing to the tool listing. The agent acts
  through the dw tools it already has (the `dw` registration above, or
  `dw.serve --mcp`); run the channel beside that connection, not instead of
  it.
- **Every workspace.** With no `--workspace` it watches the whole server, so
  a session that moves with `use_workspace`, or works in a workspace other
  than the default, still hears its notes. Each event names its workspace,
  and its `get_request` call passes it. `DW_MCP_WORKSPACE` does not narrow
  the channel: it picks where a session starts, not what it hears.
  `--workspace` pins the channel to one workspace. On a server older than
  `GET /api/requests` it watches the default workspace (or
  `DW_MCP_WORKSPACE`), as before, says so once on stderr, and asks for the
  route again about every five minutes, so a server updated under a running
  channel is found without restarting the session.
- **Two sessions on one server.** A channel that watches everything tells its
  session about notes on every workspace's requests. Two sessions open on
  one server both hear each note; the agent acts only on a request it is
  working on (the event names it). Pin each session's channel with
  `--workspace` to keep them apart.
- **Polling.** Every `--interval` seconds (default 10, at least 2) it reads
  the server's open requests (`GET /api/requests`, one read for every
  workspace; the workspace's list when pinned), and then only the open
  requests whose revision moved: an idle server costs one request a tick.
- **Which notes.** A note *waits* while its request is open, its item is not
  dropped, and the agent has not written the request since the note was
  saved - the rule behind the page's "Nothing is sent to the agent" line. A
  waiting note is announced once, by request, note id and the time of its
  last text change: edit it and it is announced again; a second note on the
  same item is a new event, never a replacement of the first. Once the agent
  has written (`set_request`) it is not announced again.
- **At connect.** A few seconds after the handshake (one interval, at most
  5 seconds, so Claude Code is listening), notes already waiting are
  announced as one `kind="notes_waiting"` event per workspace that lists them (each
  clipped to 300 characters, its references on the lines under it). Those predate the session, so the agent is told to say what
  is waiting and to confirm before spending GPU time on them. A note saved
  after that is a `kind="note"` event, quoted whole (the ledger's 4000
  characters), which the agent acts on.
- **What the agent does.** The channel's instructions tell it to read the
  plan with `get_request` first (the note may have been edited or cleared),
  act through the normal tools under [the cost gate](#the-cost-gate), and
  record what it did in `set_request`'s `why`. That write is the answer:
  the page then says the agent has updated the plan since the note. Nothing
  is sent back through the channel.
- **When the server is away.** An unreachable server, a rejected token, a
  timeout or an unreadable `requests.json` is written to stderr once and
  retried, the delay doubling up to five minutes; the process stays up. A
  fault in part of the ledger (one request, or one workspace's unreadable
  `requests.json`) is named on stderr once but does not slow the poll: the
  rest is still read every interval, and what the channel knew of the part
  it could not read is kept, so its notes are not announced twice.
  Events are not queued across a restart: a note is either still waiting
  (and in the next session's digest) or answered.

### Is a session listening?

The web UI labels the note's save button by whether a channel is running. The
channel marks each read of the request list with an `X-DW-Notes-Channel: 1`
header, and the server remembers, in memory only, when a marked read last
came for each workspace; a marked `GET /api/requests` counts for every
workspace, including one made after it. `GET /api/workspaces/{name}/notes-channel` answers
`{listening, last_seen}`: `listening` is true when a marked read came in the
last 30 seconds (three intervals at the default 10). A server restart
forgets it until the next read. The button reads **Send to agent** when a
session is listening and **Save note** when none is; saving works either way.
The request page's review-hold banner reads the same answer: it says whether
a session is listening, and when none is, that nothing will run at the
deadline.

"Listening" means a session has the channel set up and is polling, nothing
more. A session started without `--dangerously-load-development-channels`
still runs the poller, so the page says "listening", but Claude Code drops
its events and the agent sees the note only when it next reads the plan. The
server cannot tell the two apart. The header is a hint for the page: anyone
holding the token can send it, and the worst result is a wrong label.

### Set it up

`dw setup` does this: it adds `dw-notes` to Claude Code at user scope
(`claude mcp add --scope user dw-notes -- <venv>/bin/dw-mcp --notes-channel`),
and `dw agent` starts a session that listens
([INSTALL.md](INSTALL.md#dw-agent)). The rest is the manual route.

Channels are stdio only, so this needs a local install of `dw-mcp` even when
the tools themselves come from a remote `dw.serve --mcp`. Add the process to
the project's `.mcp.json` under the name `dw-notes`:

```json
{
  "mcpServers": {
    "dw-notes": {
      "command": "/absolute/path/to/venv/bin/dw-mcp",
      "args": ["--notes-channel", "--url", "http://127.0.0.1:8765"],
      "env": { "DW_API_TOKEN": "${DW_API_TOKEN}" }
    }
  }
}
```

`--url`, `--token`, `--workspace` and their environment variables
(`DW_MCP_URL`, `DW_API_TOKEN`, `DW_MCP_WORKSPACE`) mean what they do for the
tool server; drop the `env` line for a loopback server with no token. Then
start the session with the preview's development flag, naming that server:

```bash
claude --dangerously-load-development-channels server:dw-notes
```

Claude Code asks you to confirm the development channel (and, the first
time, the new `.mcp.json` server), then prints `Channels (experimental)
messages from server:dw-notes inject directly in this session`. `/mcp` lists
`dw-notes` as connected with no tools. Save a note on a request page: within
the interval the terminal shows a one-line `← dw-notes: Note from the user
on request ...` and the agent starts on it.

If nothing arrives:

- `/mcp` shows `dw-notes` failed: run the `command` and `args` by hand; it
  prints why (`dw-mcp: ...`) on stderr. `claude --debug` keeps that stderr
  in `~/.claude/debug/<session-id>.txt`.
- It is connected but no event comes: the session was started without the
  flag (Claude Code then drops the events silently), or an organization
  policy blocks channels.
- The request page says no session is listening while one is open: the
  channel is pinned with `--workspace` to a workspace other than the
  request's, or it is talking to a server older than `GET /api/requests`
  and so watches only the default workspace. Drop `--workspace`, or update
  the server.
- **Protocol revision.** Claude Code does not register a server that
  negotiates MCP protocol revision 2026-07-28 as a channel. This process
  declines that revision by itself: it answers the `server/discover` probe
  with "method not found" and completes the earlier `initialize` handshake,
  so nothing needs setting. Should a Claude Code version still report it as
  connected and not a channel, force the earlier handshake from the client
  side by starting Claude Code with `MCP_PROTOCOL_NEGOTIATION=legacy` in
  **its own** environment: `MCP_PROTOCOL_NEGOTIATION=legacy claude
  --dangerously-load-development-channels server:dw-notes`. Claude Code
  reads the variable, not the server, so the server's `env` block in
  `.mcp.json` is the wrong place for it.

The `dw` plugin declares the `dw` tool server but not this one. A plugin's
MCP server starts in every session the plugin is enabled in, so declaring the
channel there would run a poller for everyone who installed the plugin, in
sessions not started to listen.

### Whose text it is

A channel puts text in front of the model as an instruction, so what matters
is who can write it. A note is written through `POST`, `PUT` and `DELETE
/api/workspaces/{name}/request-notes`, which only the user's side calls: no
MCP tool writes a note, and the ledger keeps the stored notes whatever a
`set_request` sends. The text is from whoever holds that server's token - or
anyone who can reach it, when it runs without one. **Point the
channel only at a dw server you control.** Like the tool server it refuses
to start against a non-loopback `--url` without a token. An event carries
the workspace's name, the request's id and titles, the note, and the job ids
and gallery names of the files it references; never a path on the server. The channel declares no permission relay: it cannot
approve a tool call.

## Tool reference

69 tools in six groups. Names, arguments and defaults are those registered in
`dw_mcp/tools_*.py` (wired in `dw_mcp/server.py`); each tool's own description
is the full contract. Every `workspace` argument pins that one call to a
workspace without moving the session's pin (see
[Authoring, assets and workspaces](#authoring-assets-and-workspaces)).

At a glance, by goal (the sections below group the same tools by area):

| To | Tools |
| --- | --- |
| Find a workflow | `list_workflows`, `get_workflow`, `list_guides`, `get_guide`, `get_preferences` |
| Look up what a step takes | `get_schema`, `list_pipelines`, `get_pipeline_signature`, `list_classes`, `get_class`, `list_tasks`, `get_task` |
| Check, price and save one | `validate_workflow`, `save_workflow`, `delete_workflow` |
| Run it and follow it | `run_workflow`, `wait_for_job`, `get_job`, `get_job_events`, `list_jobs`, `cancel_job`, `rerun_job`, `move_job`, `get_job_workflow`, `export_job` |
| See, hear and measure results | `list_gallery`, `get_gallery_metadata`, `get_output_image`, `get_output_frames`, `get_output_audio`, `get_output_text`, `compare_outputs`, `assess_output`, `download_output`, `delete_output` |
| Keep and reuse media | `keep_output`, `upload_asset`, `list_assets`, `delete_asset` |
| Write prompts and pick LoRAs | `list_prompts`, `get_prompt`, `get_prompt_schema`, `save_prompt`, `delete_prompt`, `list_enhancers`, `enhance_prompt`, `list_loras`, `save_lora`, `recommend_loras` |
| Organize the work | `list_workspaces`, `use_workspace`, `create_workspace`, `copy_to_workspace`, `delete_workspace`, `get_request`, `set_request`, `delete_request`, `set_note` |
| Look after the machine | `get_health`, `get_server_info`, `get_memory`, `clear_memory`, `list_models`, `download_model`, `list_downloads`, `cancel_download`, `delete_model`, `get_diffusers_state`, `update_diffusers` |

### Catalog (read-only)

The server's instructions send a client to `list_workflows` first: its
listing carries enough per workflow to choose one and know what to pass it.
A request usually names a *subject* while the catalog is written in *shapes*
(one image, an image set, one shot, a cut sequence), so decide the shape
first. `list_guides` indexes the documentation by section, and `list_tasks`
is what a shape is composed from when no stored workflow covers it;
`run_workflow` still takes an `inline_workflow` for that case.

The engine runs **one job per GPU**: one worker per `dw.serve --devices` card,
each taking jobs from one shared queue. A job record's `device` (`get_job`,
`list_jobs`) names the card it ran on, and a job started by `rerun_job`
carries `rerun_of`.

| Tool | Purpose |
| --- | --- |
| `list_guides()` | The documentation the engine serves: each guide's name, what it covers, and its section headings. Match a request's shape against a heading |
| `get_guide(name, section=None)` | One section of a guide, matched loosely (a `###` subsection resolves too, and a heading's trailing parenthesised suffix is ignored). Without `section` the answer is the guide's index: its opening, its first section, and `sections`/`withheld` naming the rest. A whole guide can cost more than the tool surface does to connect |
| `list_workflows(shape=None, traits=None, configures=None, include_models=False)` | Stored workflows. With no filter each entry is cut to `summary` and `shape` (`view: "summary"`, with a `note`). Filtered, each entry carries `summary`, `shape`, `traits`, `cost`, `observed_minutes`/`observed_runs` (this box's own finished runs), output kinds, `variable_names`, and when set `lists` (per list variable: entry fields, steps over it, default length; `cost[].per_entry` prices one entry), `constraints` and `configures`. `shape` is one of `image`, `image-set`, `image-edit`, `shot`, `sequence`, `audio`, `text`, `utility`; `traits` is comma-separated and all must match (`has-audio`, `chained`, `image-conditioned`, `identity-referenced`, `needs-input-media`, `composes-workflows`); an unknown value is a 400 listing the vocabulary. Templates only by default; `configures=<template>` lists the checkpoint configs tuned for one, `include_models=true` lists them all. `libraries` names the roots searched (`origin`, `root`, `writable`), `shadowed` the names a nearer root hides |
| `get_workflow(name, variables_only=False, workspace=None)` | One stored workflow's full JSON. `variables_only=true` returns just its variables and defaults, long strings cut to 200 characters and named in `truncated` (`shots[0].prompt` for one inside a list). A variable whose constraint says `required: true` has no default (null): give it in `arguments`, or validate and run refuse it by name |
| `get_schema(section=None)` | The workflow JSON schema (~8.6k tokens whole). `section` is one of `steps`, `pipelines`, `tasks`, `result`, `variables`, `configuration` and answers `{section, sections, elsewhere, schema}`; `elsewhere` says which section holds each `$ref` the fragment still has. An unknown section is a 404 naming the valid ones |
| `list_pipelines()` | Every diffusers pipeline class this installation provides |
| `get_pipeline_signature(name)` | A pipeline's real call arguments; for a modular pipeline class (`MiniMaxH3ModularPipeline`), its block graph's inputs |
| `list_classes(kind)` | Class names of one kind: pipelines, models, schedulers or quantization |
| `get_class(name, target="init")` | A class's argument schema at the entry point a workflow reaches it by: `init` the constructor (quantization configs, schedulers), `call` a pipeline's `__call__`, `load` `from_pretrained` plus the curated loading knobs |
| `list_tasks()` | Every task command a task step can name |
| `get_task(command)` | A task command's argument schema |
| `list_models()` | What the Hugging Face cache holds, largest first. Each row's `last_job_use` is when a dw job that named the repo last started (epoch seconds, `null` if none has); `last_accessed` is the files' atime, the fallback when it is `null` |
| `get_memory(device=None)` | VRAM and RAM per card in `workers` (the top level repeats the first card; `device`, e.g. `cuda:1`, asks for one). `gpu_*` is the card. `host_memory_rss_mb` / `host_memory_peak_rss_mb` are the worker's resident and peak host memory, beside the machine's `host_memory_total_mb` / `host_memory_available_mb`; on Linux `host_memory_rss_anon_mb` / `host_memory_rss_file_mb` split resident memory into owned pages and mapped checkpoint pages the kernel can drop. `host_pinned_reserved_mb` / `host_pinned_allocated_mb` are torch's pinned-host cache, part of RSS and invisible to `gpu_*`. A host field the platform cannot measure is absent. `live: true` is a reading taken now; `live: false` with `info: null` means nothing is resident; `live: false` with `info` is a cached reading with `reason` (`job_running`, `worker_stopped`, `worker_busy`, `worker_unreachable`) and `age_seconds`. Compare only live readings |
| `get_health()` | Liveness and which machine answered: `version`, `device`, `worker_alive`, queue depth, and `workers` (per card: `device`, `name`, `vram_gb`, `alive`, `current_job`, `host_memory_rss_mb`, and `workspace` of the running job while one runs). The top-level `current_job` is the longest-running job. `worker_alive: false` is the normal idle state before the first job; a memory clear frees models but keeps a live worker process (same pid) |
| `get_server_info(cache_entries=False)` | `device`, `version`, this session's `workspace` and its `directories`, the bind address and port, `auth_required`, `trust_workflows`, the MCP mount, and `runtime` (Python, torch, CUDA build, NVIDIA driver, and the diffusers, transformers, accelerate, bitsandbytes, peft, safetensors and sentencepiece versions, `null` when not installed). Check `device` before authoring: CUDA-only choices (bitsandbytes, `torch.compile`, flash attention) fail on `mps` or `cpu`. `caches` sizes dw's disk caches (`inductor`, `triton`, `quantized`); `cache_entries=true` lists the quantized cache's entries. `storage` sizes the job history (rows, oldest, newest) and the logs (backups, total), read-only. No tool clears a cache; that is `DELETE /api/caches/{name}` ([SERVER.md](SERVER.md)) |
| `get_preferences(key=None)` | The `preference:` ladders: per key the `ladder` (tier → ordered targets, the first that fits this host wins), its `source` (`shipped`, or `server` when this server's overlay replaces the key) and `etag`, plus `default_tier`, the tier a reference without `tier` resolves at. `resolutions` gives this host's pick per tier, with each target skipped and why (`mps-only`, ...), or the refusal validate would give. It makes no Hub calls, so a gated or undownloaded target shows up only in validate's plan. Read-only: a server's ladders are set over REST (`PUT`/`DELETE /api/preferences/{key}`, [SERVER.md](SERVER.md)) |
| `list_jobs(limit=20, status=None, workspace=None, request=None)` | Queued, running and recent jobs, **newest first**, with queue position, `device`, `acknowledged` and (when held for host RAM or behind busy cards) `waiting_for`. `status` is one state or a comma-separated set of `queued`, `running`, `succeeded`, `failed`, `cancelled`. `request` (`"<id>"`, or `"<id>/<item>"` for one item) keeps the jobs linked to that ledger request. `total`, `truncated` and `next` show a cut answer. Without `workspace`, a named workspace lists its own jobs and the default lists every job |
| `list_gallery(limit=50, subfolder=None, only_orphans=False, workspace=None, folder=None, version=None, media=False, role=None, request=None, offset=0)` | Generated files, newest first; `offset` skips entries, so `offset=limit` is the second page, of files or orphan `runs` (`request`: `"<id>"`, or `"<id>/<item>"` for one item, keeps the files of runs whose jobs are linked to that ledger request), named `<workflow>/<run id>/<file>` (`<file>` may sit in a subfolder: `final/episode.mp4`). Each entry carries `folder`, `subfolder` (`final`, `intermediate`, `''` or any path the workflow wrote), `role` (`final`, `intermediate`, or null; see `dw/roles.py`), `starred` when kept in the web UI, `run_id`, `version` and a workspace-scoped `url` (a hand-built `/outputs/<name>` 404s outside the default workspace). `version` is the run's ordinal (`v5` in the UI): assigned when the run opens, never renumbered, `null` in the flat layout; `output:<folder>/v5/<file>` names a file by it. `folder` with `version` lists one run. `role=["final"]` lists only deliverables. `only_orphans=True` returns run directories with no media (`runs`, each `{name, mtime}`), each a name `delete_output` accepts |
| `get_gallery_metadata(name, envelope=False, workspace=None, interval_seconds=None, include_workflow=True)` | What produced a file and what it measures. `name` may be an `asset:` reference, for an input's duration, frame count, fps and sample rate before a run (`source` says which; `job` is null). Only an image or an .mp4/.mov saved with `embed_metadata` carries `metadata`; for any other file it is null and `next` points at `get_job_workflow(job_id)` when the job is known. `include_workflow=false` omits the embedded workflow. `media` holds duration, rates, channels, fps, size and peak/mean dBFS; an image with transparency data also has `media.alpha` (`min`, `max`, `transparent_fraction`, `partial_fraction`, `opaque_fraction`); `findings` lists each level problem (`full_scale`, `near_silent`, thresholds in `dw/audio_qc.py`) with its fix, and `alpha_opaque` (info) for an alpha channel that is opaque everywhere. `envelope=true` adds `media.envelope` (`rms_dbfs`, `peak_dbfs`) per second or per `interval_seconds` (0.05 to 3600; over 2400 bins is refused). `media.pcm_sha256` hashes the decoded samples; two hashes compare only when `sample_format`, `frames`, `sample_rate` and `channels` agree. `media.shots` places a joined output's shots (`{name, start_frame, num_frames, start_sample, num_samples}`). For an `.otioz` (`export_timeline`), `media` is the timeline: `tracks` (clips in order with name, frames, seconds and media member), `has_audio_track` and `members` |

### Media

| Tool | Purpose |
| --- | --- |
| `get_output_image(name, max_dimension=768, workspace=None, crop=None)` | A generated image, downscaled to `max_dimension` on its longest side, with a text part reporting `original_size`, `returned_size` and `bytes`. `crop` is `[x, y, width, height]` in the original's pixels, cut before the downscale and reported back clamped |
| `get_output_audio(name, start=None, duration=None, workspace=None)` | A soundtrack (an audio output, or a video's muxed track) as base64: its own encoding when whole, WAV when excerpted. A whole clip over the 4MB budget is refused, not cut; ask for `start`/`duration` in seconds, and the text part names the excerpt (`excerpt: 2.0s from 10.0s of 240.0s`) |
| `get_output_frames(name, at=None, seams=None, count=None, boundaries=None, names=None, max_dimension=512, hear=None, workspace=None, crop=None)` | A video as frames. One selector per call: `count` (an evenly spaced contact sheet), `at` (seconds or `"frame:N"`), or `seams` (true, or seam numbers from 1: the frame pair across each join, with `difference`, the mean pixel change 0-255). `boundaries` and `names` modify `seams` only; passing either with `at` or `count` is refused. On an output joined from shots, `seams` reads the recorded `media.shots`; for any other file pass `boundaries` (each later shot's first frame) and `names`. `crop` is `[x, y, width, height]` in source pixels, cut before any downscale. Over the 4MB budget, tiles shrink together. `hear=N` adds N seconds of soundtrack centred on each `at`; a mute clip says `no soundtrack` |
| `get_output_text(name, max_characters=20000, workspace=None)` | A text output (a prompt enhancement, any `text/plain` or JSON result), with its real length and whether it was truncated |
| `assess_output(name, probe=None, detail=False, workspace=None)` | Measures a finished cut in the server process without queueing: `analyze_shots`, `analyze_seams`, `analyze_sync_drift` and `analyze_held_frames` over one decode, using the shot boundaries its run recorded (the manifest, or the `keep_output` sidecar for an asset). Returns merged `findings` (`{rule, severity, at, value, threshold, says}`) with `rules_applied`, `rules_skipped` and `not_applicable`; `detail=true` adds each probe's body under `probes`; `probe=` returns one probe's body, and an unknown name is refused first. Findings are places to look, not verdicts. See [Assessing a run's output](WORKFLOW_GUIDE.md#assessing-a-runs-output) |
| `compare_outputs(names, at=None, crop=None, baseline=None, max_dimension=384, texture_bands=False, workspace=None)` | 2-8 outputs (gallery names or `asset:`) as one grid, a row per output and a column per moment, or 2-16 when every one is a still image: tiled in a near-square grid of `ceil(sqrt(n))` columns in input order, each tile labelled `rXcY #N` and its name, each `rows` entry carrying its tile's `position` (`row`, `column`) and the text saying where each sits (9+ with any video is a 400 naming 8); with PSNR (`psnr_db`), SSIM (luma, 11x11 Gaussian, sigma 1.5) and `mean_abs_diff` (0-255) against `baseline` (default the first name), per column and as mean/min/max. `at` is 1-8 moments (seconds or `"frame:N"`; negative is a 400), resolved to one frame index against the baseline and read at that frame in every output; default 4 evenly spaced frames of the shortest video. A frame past an output's end is a blank cell (`past end (N frames)`); `fps_differs` flags mismatched rates. One shared `crop` `[x,y,w,h]` is shown and measured; a list of one box per name is display only. A crop must lie wholly inside every frame (400). A size mismatch gives null metrics, never a resize. The grid is held to 4 MiB, every cell shrinking together (never below 64 px a cell, counted along the grid's longer side of cells). `texture_bands=true` adds RMS texture energy per band (`fine` 2-8 px, `mid` 8-32, `coarse` 32-128) for `luma`, `chroma_rg`, `chroma_bg`, plus `texture_ratio` against the baseline; it needs one shared crop of at least 16 px a side, or none, and allows a single name. Errors: 400 bad shape, crop out of bounds, every moment past every end, or not an image or video; 404 unknown name; 413 over the decode pixel limit; 422 undecodable |
| `download_output(name, destination=None, overwrite=False, workspace=None)` | Saves one output, any type, to disk on the machine running the MCP server, and returns only where it landed. `destination` is a path or a directory (`~` expands, parents are created); a `..` segment is refused; an existing file needs `overwrite=True`. Over stdio, no `destination` saves under the output's name in the working directory. Over `dw.serve --mcp` the file lands on the server, confined to the workspace, and `destination` is required; use the entry's `url`, the inline tools, or `keep_output` instead |
| `delete_output(name=None, workspace=None, job_id=None)` | Permanently removes one generated file, or a whole run: `name` as `<workflow>/<run id>`, or `job_id` (`DELETE /api/jobs/{id}/run`, which answers `job_id`, `run_dir`, `deleted`, `run_swept`). Exactly one of the two. A job with no run directory, an unknown one, or one still queued or running is an error. A `job_id` delete goes to the workspace the job ran in |

### Authoring, assets and workspaces

A server can hold several workspaces, each with its own `workflows/`,
`assets/` and `outputs/`, all sharing one prompt library and one shared asset
library. `use_workspace` sets the one this session reads and writes; a session
starts in `default`. See
[Workspaces](WORKSPACES.md#several-workspaces-on-one-server).

The pin is state on `client.py`'s `DwClient`. A stdio `dw-mcp` has one per
session, but `dw.serve --mcp` builds one client for every agent it serves, so
on that surface the pin is **shared by every connected caller**: another
client's `use_workspace` or `create_workspace(use=true)` moves your pin
without your session calling either. Both tools add a `warning` to their
result on a mounted server when they overwrite a pin that pointed somewhere
other than `default`; the other session gets no warning. A caller that needs
isolation on a mounted server passes `workspace=` on every call that takes it.

| Tool | Purpose |
| --- | --- |
| `validate_workflow(workflow=None, name=None, inline_workflow=None, workflow_path=None, workspace=None, arguments=None, device=None)` | Free and instant: schema, real pipeline signatures, references and arguments. Exactly one of `workflow` (inline, an object or a JSON-encoded string) or `name` (a stored workflow); `run_workflow`'s spellings `inline_workflow` and `workflow_path` are accepted too. By name, the workflow file's own directory is the base directory, as a run sees it. `errors` lists every violation with its JSON path (a `previous_result:` naming no earlier step among them); `warnings` covers what runs but is probably wrong (a signature mismatch, a list entry key no step reads, a value the workflow rounds up). Pass the `arguments` you will run with: an undeclared name, a value that will not coerce, a value outside a declared bound, and an `asset:`/`prompt:`/`output:` reference that reaches nothing are each reported at `arguments.<name>`; `checked_arguments` says what was covered. Also checked: a reference set the model would refuse (too many images, videos or audio clips; for MiniMax-H3, audio as the only reference), an unwritable `result.subfolder` or `file_base_name`, and each sub-workflow step. A valid answer carries `plan`: `fingerprint`, step count, list lengths, `downloads_required`, `estimate` (with `basis`), `host_memory` (`{projected_mb, basis, runs}`, plus `inherited_from`, the catalog template that priced it, when `basis` is `inherited`), `elided_steps` (steps nothing reads and that save no file, which do not run) and `licenses` (the terms the catalog declares for the models the run loads, the root's and every composed or preference-resolved child's; quote them with the estimate; absent when none is declared). `device` (`"cuda:1"`) prices the plan for the card `run_workflow(device=...)` pins to: `estimate.priced_for`, the observed-cost bucket and the cache probe are that card's; an unknown card is refused, naming the server's cards. Without it the plan is priced for the card the run would be routed to. `plan` is null when it could not be built |
| `list_workspaces(detail=False)` | The workspaces and which one this session uses. Entries carry `name`, `default`, `usage` and any `note` (clipped, `note_truncated`); `detail=true` adds each entry's folder paths |
| `use_workspace(name)` | Work in that workspace for the rest of the session. Checked against the server, so a typo fails here. On a mounted server the pin is shared (above) |
| `create_workspace(name, use=False)` | Create a workspace; `use=true` also switches to it. A reserved name is refused in any letter case, and so is a name the root already holds as a file or folder. The result names the workspace (`name`, `default`, `current`, `next`), not its folders |
| `copy_to_workspace(destination, runs=None, assets=None, source=None)` | Copy runs (`<workflow>/<run id>`, or `<workflow>` for all its runs) and assets (a path as after `asset:`, or a folder `proj/`, keeping path, note and kept shots) into another workspace. `source` defaults to the session's workspace. No `acknowledged_cost`. Media is hard-linked (a real copy across devices), JSON sidecars are copied. All or nothing: what the destination already has is skipped as `already_present`, a different file at an asset's path refuses the whole request, a `vN` in use is renumbered (`renumbered`). Warnings: `unresolved_output_refs`, `absolute_paths`, `no_jobs`. A copied run has no job record. A run whose job is queued or running is refused. To move, copy then `delete_output` / `delete_asset`. See [Workspaces](WORKSPACES.md#copying-between-workspaces) |
| `delete_workspace(name, acknowledged_cost=False)` | Permanently delete a workspace and everything in it. Without the acknowledgement the server refuses (409), reporting what it would remove |
| `list_assets(detail=False, workspace=None, limit=50, prefix=None)` | Input media on the server, each with its `asset:` reference, newest first. Entries carry `name`, `reference`, `kind`, `size`, `origin` and any `note`; `detail=true` adds `folder`, `mtime`, `url`, `writable`, and `absolute_url`/`used_by` when set. `prefix` keeps names starting with it (`cast/`); `total` counts all matches. `libraries` and `shadowed` are as in `list_workflows` |
| `keep_output(name, asset_name=None, overwrite=False, shared=False, workspace=None, note=None)` | Keep a generated file as an input asset under a stable `asset:` name, copied on the server. `asset_name` may name a folder and takes the file's extension when it has none; `shared=true` keeps it in the shared library, where a recurring cast belongs. `note` defaults to the source file's note |
| `set_note(target, note=None, workspace=None)` | Set the note (plain text, up to 4000 characters) on a run (`<workflow>/<run id>`), an output file, `asset:<name>` or `workspace:<name>`; null or `""` clears it. Returns `{target, note, note_source}`. Listings clip notes to 200 characters (`note_truncated`); `get_job` and `get_gallery_metadata` return them whole, and `get_job` shows the current note |
| `get_request(request=None, workspace=None)` | Read the workspace's requests ledger (`requests.json` at its root). With no `request`, every request newest change first, with item counts by status (`revised` when any), `ready` (items a job could be queued for now) and `cover` (up to three outputs of the latest results); with one, its whole plan: the user's `notes` on it, every item with its `notes` and its derived `status` (`revised`: the plan moved after its take, with `revised_because`, which names `prompt:<name>` when a saved prompt the item's arguments reference changed its text; see [WORKSPACES.md](WORKSPACES.md#requests)), `ready`, `attempts`, `result` and `spent_minutes` (from the jobs linked by `run_workflow(request=...)`), the request's `spent_minutes` and `remaining_minutes` (wall-clock minutes of the linked jobs and the open items' estimates, not GPU time), its `close_proposal` when there is one, and its history. Each attempt and result carries `output`, `{name, kind}` of the one file that stands for the job - a gallery name the output tools take |
| `set_request(request, revision, why, title=None, goal=None, items=None, prompt=None, state=None, propose_close=None, workspace=None, purge=None, item=None)` | `item` in place of `items` (with only `revision` and `why`) appends one new item, or a list of them in order at one revision with one `why`, to an open request, every stored item kept as stored. All or nothing: a key already stored is `item_exists`, a key twice in the list `duplicate_item`, each naming the key, and nothing is written. Otherwise: Write one request's whole plan against the `revision` it was read at (0 creates it); another revision is refused with `stale_revision` and the current one. `prompt` is the user's ask, set on create only. Items match by `key`: one left out is deleted, or kept as dropped when jobs link to it; `purge` lists dropped keys to remove for good. `why` is one line, at most 200 characters, saying what changed. `state: "open"` reopens; only the user closes: `propose_close: {state, reason}` (`done` or `abandoned`, one line) proposes it, and the request stays open until the user accepts or declines (`get_request` shows `close_proposal.outcome`); `propose_close: null` withdraws it; left out sends nothing. A closing `state` is refused `close_needs_user`. The user's `notes`, on the request and on an item, are theirs: read them with `get_request` and act on them; this tool never sends one and the server keeps what is there. A note is `{id, text, created, at, refs?}`; each ref is `{item, job?, output?, kind?, attempt?, gone?}`, naming the item, take (`attempt`, 1-based) and file the note is about, and `gone` marks one that no longer exists. An item's `accepted` takes `{"job": id}` (or a bare job id): a succeeded job linked to that item - how a keeper is recorded in a request, not `set_note`. `ledger_full` means 100 open requests: propose a close or delete one. See `get_guide("workspaces", section="Requests")` |
| `delete_request(request, revision, workspace=None)` | Remove one request from the ledger at the `revision` it was read at (`stale_revision` otherwise). Only the ledger entry goes: every linked job keeps its history row, its `request`/`item` and its files, and the `request` filters still find them, but a request later created under the same id does not take them as its attempts. Refused with `request_has_active_jobs` while a linked job is queued or running. Answers `{id, workspace, deleted, revision, linked_jobs}` |
| `upload_asset(file_path=None, content=None, asset_name=None, shared=False, workspace=None, note=None)` | Put an image, video, audio file or `.cube` LUT into the asset library and get its `asset:` reference. Exactly one of `file_path` (read on the machine running the MCP server, up to 200MB) or `content` (base64 inline, up to 4MB; `asset_name` required). The file is stored under the library's `uploads/`, named `asset_name` when given (`cast/priya-voice.wav`, folders allowed, the extension matching the file's kind) and randomly otherwise; `shared=true` uses the shared library |
| `delete_asset(name, workspace=None)` | Permanently remove one asset, by the name `list_assets` reports, from whichever library holds it (the workspace's own before the shared one). One from a read-only examples library is refused. A workflow still carrying the reference stops loading |
| `save_workflow(name, workflow=None, patch=None, workspace=None)` | Save into the writable workflow directory, overwriting a workflow of that name there; `name` may include folders. Exactly one of `workflow` (the full document) or `patch` (a JSON Merge Patch, RFC 7396, onto the stored definition: `null` deletes a key, a list is replaced whole). Either may be a JSON-encoded string. A name that resolves to a read-only source is not overwritten: the copy lands in the writable directory and shadows it |
| `delete_workflow(name, workspace=None)` | Permanently delete a stored workflow. One from a read-only examples directory (`writable: false`) is refused |

### Prompts

A workflow argument written `"prompt:name"` or `"prompt:folder/name"` resolves
against the stored prompt library at load time, so a workflow and the text it
references can be written in the same session. This group also holds the
enhancers and the LoRA catalog.

| Tool | Purpose |
| --- | --- |
| `list_prompts(tag=None, intended_model=None, include_text=False)` | Stored prompts: `description`, `intended_model`, `tags`, `text_chars`, `origin`, `writable`; `libraries` and `shadowed` as in `list_workflows`. Bodies only with `include_text=true`, which for the whole library is too large; filter first |
| `get_prompt(name)` | One stored prompt's full definition |
| `get_prompt_schema()` | The JSON schema a stored prompt must satisfy, on its own route so a prompt named `schema` cannot shadow it |
| `save_prompt(name, prompt)` | Save a prompt, overwriting one of that name. The server validates it, and refuses a `text` that begins with a reference prefix (`variable:`, `previous_result:`, `constant:`, `asset:`, `output:`, `prompt:`) |
| `delete_prompt(name)` | Permanently delete a stored prompt. A workflow referencing it fails to load |
| `list_enhancers()` | The presets `enhance_prompt` accepts |
| `enhance_prompt(idea, preset="h3", model_name=None, device=None, acknowledged_cost=False)` | Expand a short idea into a full prompt with a language model. Queued as an ordinary job behind the cost gate; the text is the text file in the finished manifest (`get_output_text`) |
| `list_loras(model=None, workflow=None, status=None, tag=None)` | LoRAs tried on a base model (proven, trial or rejected) with `use_when`, `trigger` and `scale`; exact match on the base. Guide: `loras` |
| `save_lora(name, entry)` | Save a catalog entry, overwriting one of that name; promote a trial to `proven` with its job in `evidence` |
| `recommend_loras(model, query, limit=8)` | Catalog LoRAs ranked against a style request, then Hugging Face Hub adapters of that exact base. The one tool that queries the Hub (`open_world_hint`); no download, no GPU. A failed or busy Hub returns the catalog rows plus `hub_error` |

### Diagnose

| Tool | Purpose |
| --- | --- |
| `run_workflow(workflow_path=None, inline_workflow=None, workflow=None, name=None, arguments=None, acknowledged_cost=False, workspace=None, wait_seconds=0, note=None, request=None, device=None)` | Queue a workflow. Exactly one of `workflow_path` (a catalog name from `list_workflows`, with or without `.json`, or a path on the server) or `inline_workflow` (an object or JSON-encoded string); `validate_workflow`'s spellings `name` and `workflow` are accepted too. `arguments` overrides variables by name and is checked as `validate_workflow` checks it; a bad one is refused before queueing. `acknowledged_cost` is `true` or the bound `{fingerprint, minutes, downloads}` from the validate plan; a 409 means the plan changed and carries the new estimate. Returns once queued, unless `wait_seconds` > 0: then it waits as `wait_for_job(job_id, timeout_seconds=wait_seconds)` would, under the same cap, and adds that wait's fields. `note` says what the run tests (see `set_note`). `device` pins to one card, e.g. `cuda:0`; the job waits for it (`get_health` lists the cards). `request` is `"<request-id>/<item-key>"`: it links the job to that ledger item (exactly one `/`, refused before any call otherwise; each half must meet the key rule, a 422 from the server before anything queues, as is the server's 422 `unknown_request`, `request_closed`, `unknown_item` or `item_dropped` is shown as its message). See `get_guide("workspaces", section="Requests")` |
| `get_job(job_id)` | Status, warnings, output manifest, error and traceback. Each manifest entry's `subfolder` is the one the step declared. A running job carries `progress`; a job held for host RAM or behind busy cards carries `waiting_for`. `host_memory_job_peak_committed_mb` is the job's peak committed host memory, the figure the host-RAM gate projects from (null until a reading lands). `acknowledged_cost` is the bound acknowledgement, with `unpriced_reason` when its plan had no figure: taken from the server's own plan when the job was queued, never from what the caller sent |
| `get_job_workflow(job_id)` | The workflow the job ran (`GET /api/jobs/{id}/workflow`, [SERVER.md](SERVER.md#jobs-api)). `realized: true` pins every mutable input (arguments, seed, prompts, `output:latest`); `false` is the submitted definition of a job from before run tracking. `seed_variable` names the variable `rerun_job(new_seed=true)` draws into. Pass it to `save_workflow` to keep it |
| `export_job(job_id, overwrite=False)` | Gather a finished job into `<workspace>/exports/<job id>/` **on the server machine**: the realized workflow, the manifest, the job row, a README, and copies of its assets, earlier-run inputs and outputs (`total_bytes` is what was copied). Returns the directory, a zip URL, the file list and the total. The zip `open_url` needs no token: fetch it (prefixing a relative URL with the server address) and unpack it into `exports/` in the session's working directory; it unpacks into one folder named after the job id. `auth_required: true` would mean a gated zip, to hand to the person. Refuses a running job, and an existing export without `overwrite=true` |
| `get_job_events(job_id, after=-1, limit=200, kinds=None)` | A page of progress events. `after` is exclusive: pass back `last_seq`. Each event's `at` is seconds since the job started. `kinds` (e.g. `["log", "warning"]`) filters the page, which `memory` events otherwise dominate. A `phase_stall` entry is a watchdog notice every ~30 s of a quiet phase, not evidence of a hang |
| `wait_for_job(job_id, timeout_seconds=20)` | Block until the job is terminal or `timeout_seconds` elapses. One call blocks for at most the server's cap (`DW_MCP_MAX_WAIT_SECONDS`; the tool's description states the live value); a larger timeout is clamped, and every reply carries `waited_seconds`, `timeout_requested_seconds`, `timeout_applied_seconds` and `timeout_capped`. On `still_running: true`, call again. While it blocks it sends MCP progress at least every 15 s, to a client that asked for progress, so the client's idle limit does not cut a long wait; how far a deployment can raise the cap is [Client time limits](#client-time-limits). Returns a slim job: status, warnings, error, `run_id`, `run_version`, the manifest once finished, `progress` while running, `waiting_for` when held, and `host_memory_job_peak_committed_mb` |
| `cancel_job(job_id)` | Ask a queued or running job to stop. A running job stops at the next denoise or step boundary. A job that reaches none has its worker killed and ends `cancelled`: after 30 s in a load or task step, after 300 s in any other phase (`cancel_requested` till then). The next job starts a new worker with nothing cached |
| `clear_memory(device=None)` | Drop every loaded pipeline and the step cache on each idle card (`device`'s alone when named), so a seeded workflow regenerates on its next run. A busy card is skipped (`workers` reports `job_running`); a 409 when no card asked about is idle. It frees memory only: the worker process stays alive with the same pid |
| `rerun_job(job_id, acknowledged_cost=False, new_seed=False, arguments=None, restart_batch=False)` | Queue a fresh job from a previous job's stored specification, behind the same gate as `run_workflow`. `restart_batch=true` on a `server restart:` tombstone reruns every job that restart cancelled, oldest first, each in its own workspace with `rerun_of`: without `acknowledged_cost` it answers a preview (`would_queue` with each member's estimate, plus `skipped`) and queues nothing; a member already rerun is skipped as `already rerun as <id>`; `new_seed` and `arguments` are refused with it, as is a bound acknowledgement ([After a restart](SERVER.md#after-a-restart)). Without `new_seed=true` a seeded rerun repeats its arguments exactly and the step cache serves it from the earlier files (`reused: true`). `arguments` overrides variables over the stored ones (a draft promoted with `{"tier": "standard"}`, which keeps the draft's staging at the same seed; `best` re-stages, so it is a render of its own). A rerun with `arguments` keeps the original's seed unless `new_seed` - one the template drew at run time is read from the original's realized workflow, and when that is gone the job carries a `rerun_seed_unknown` warning and draws a fresh one. An undeclared name is a 400, the seed variable cannot be overridden together with `new_seed`, and a bound `acknowledged_cost` is checked against the plan of the merged arguments, so validate first. The new job's `overrides` records what differed |
| `move_job(job_id, direction)` | Reorder a queued job: `direction` is `up`, `down`, `front` or `back` |

### Models

`list_models` (above, under Catalog) reports the cache. Read a repo's last use from `last_job_use`, and from `last_accessed` (file atime, unreliable) only when that is `null`.

| Tool | Purpose |
| --- | --- |
| `download_model(repo_id, acknowledged_cost=False)` | Fetch a whole model repo at `main` into the cache; returns once the download starts. It does not pre-fetch a single pinned file a task names; the task fetches that on its first run |
| `list_downloads()` | Downloads running or recently run |
| `cancel_download(download_id)` | Stop a running download; the record shows `cancel_requested: true` until `cancelled`. Partial files stay cached and resume on a retry |
| `delete_model(repo, acknowledged_cost=False)` | Delete every cached revision of one repo. Not recoverable locally |
| `get_diffusers_state()` | Installed diffusers version, its git commit, and any update in flight |
| `update_diffusers(acknowledged_cost=False)` | Upgrade diffusers to GitHub HEAD in the background |

The server refuses `delete_model` and `update_diffusers` while a job is
running or queued, and `delete_model` while a download is active, and says
why.

## The cost gate

Seven tools refuse unless `acknowledged_cost` is set. Each refuses in its own
words.

| Tool | What it commits |
| --- | --- |
| `run_workflow` | Minutes of GPU time on a card the queue could give another job |
| `rerun_job` | The same run, from a stored spec; ungated, any job id would bypass the gate. Its `restart_batch` form commits a whole restart's tombstones at once, so without the acknowledgement it only previews them |
| `download_model` | Tens of gigabytes of network and disk |
| `delete_model` | Cached weights, unrecoverably |
| `update_diffusers` | Replacing the installed library with an untagged development build |
| `enhance_prompt` | A real job, delaying any generation behind it |
| `delete_workspace` | Every workflow, asset and generated file in a workspace, unrecoverably |

`cancel_job` and `cancel_download` are not gated: they end a cost.

The acknowledgement can be bound to the quote. Pass
`acknowledged_cost={"fingerprint": plan.fingerprint, "minutes":
plan.estimate.minutes, "downloads": [...]}` from `validate_workflow`'s `plan`,
and the server refuses with 409, naming the new plan, if the run's shape
changed since (a longer list, an edited stored prompt, weights that now need
downloading). The `plan` passed unedited binds the same way: with no
`downloads` key, its `downloads_required` repos and `estimate.minutes` stand
in. Bare `true` is for a `plan` that came back null. The job records the form
it got (`acknowledged: none | boolean | bound`). A plan with `minutes: null`
and an `unpriced_reason` keeps that reason on the job's `acknowledged_cost`,
and a 409 quotes it ("unpriced: ...") in place of the bare null.

The flag does not make a tool wait. The five that start work return once it is
queued or started; `delete_model` and `delete_workspace` complete before they
answer.

The loop ([The loop](WORKFLOW_GUIDE.md#the-loop) is the full version):

1. `validate_workflow` with the `arguments` you will run with. Quote its
   `plan`: `estimate.minutes` with its `basis`, and each `downloads_required`
   entry (task repos and single files included) as its own line.
2. `run_workflow` with `acknowledged_cost` bound to the plan (or `true` when
   there was none); it returns a `job_id`.
3. `wait_for_job(job_id, timeout_seconds=...)`, asking for the estimate plus a
   margin and calling again on `still_running: true`; or `get_job_events`,
   passing back `last_seq` as `after`, for incremental progress.
4. `get_job(job_id)` for the manifest, or the error and traceback. A pipeline
   step's entry carries `timing` (load, encode, denoise, decode and save
   seconds; [WORKSPACES.md](WORKSPACES.md#step-timing)).
5. `get_output_image(name)`, `get_output_frames(name, count=12)` and
   `get_output_audio(name, start, duration)` to judge the result.

While a job runs, `get_job` and `wait_for_job` carry `progress`: the step, the
phase (`loading`, `generating`, `decoding`, `saving`) with the model in
`phase_detail`, `seconds_in_phase`, `seconds_since_event`, and
`denoise_step`/`denoise_total_steps` (null until the denoise loop starts). A
run is healthy while `denoise_step` moves between polls minutes apart, and
stuck when it is a number that stays put while `seconds_since_event` climbs.
Two silent stretches are normal: the lead-in under `generating` with a null
`denoise_step` (prompt and reference encoding plus the first denoise pass;
several minutes on MiniMax H3 with a video reference), and `saving`, where the
counter sits at its total. `get_job_events` carries a `log` line per top-level
modular block (`MiniMaxAI/MiniMax-H3: vae_encoder`) and per file written
(`writing shot.mp4 (121 frames)`, `wrote shot.mp4 in 1.3s (1.4 MB)`).
Gaps between denoise steps are uneven under a transformer block cache.
Measured lead-in figures and every field are in
[Progress on a running job](SERVER.md#progress-on-a-running-job) and
[Progress events](SERVER.md#progress-events).

## Security

`dw_mcp` adds no authentication of its own and inherits the REST API's
posture, described in [Security](SECURITY.md): an opt-in bearer token
(`--token` / `DW_API_TOKEN`) on `/api/*` and `/mcp`, `Origin` and `Host`
header checks, and `dw/security.py` path confinement for every workflow,
gallery, asset and prompt path a tool sends. Nothing under `dw_mcp/` loosens
that confinement.

Two tools touch a file outside the API, and whose machine "local" is depends
on the transport:

- **`download_output`** writes a file. Over stdio `dw-mcp` it writes anywhere
  the user's own process may, like a shell redirect. Over `dw.serve --mcp` it
  writes on the server, confined to the workspace: an absolute or `~` path
  outside it is refused, a relative one is joined onto the workspace, and
  `destination` is required. Containment is checked on the
  resolved real path. On both transports a `..` segment is refused and an
  existing file needs `overwrite=True`.
- **`upload_asset(file_path=...)`** reads a file. Over stdio it reads what the
  user may. Over `dw.serve --mcp` `file_path` is confined to the server's
  workspace, workflows, assets, outputs and prompts directories, and the
  refusal comes before the file is looked for, so it is not a path-existence
  oracle. `content` names no path and is not confined.

`dw-mcp` reaches a `dw.serve` on another machine only when that server has a
token and the same token is passed here; it refuses to start otherwise. The
token is the only authentication and the connection is plaintext HTTP: use a
network you control, or Tailscale or a TLS proxy beyond that
([REMOTE.md](REMOTE.md)). `dw.serve --mcp` serves this tool surface at `/mcp`
behind the same token, and refuses to start on a non-loopback host without one.

`save_workflow` and `run_workflow` let an MCP client write and then run a
workflow, and a workflow can execute arbitrary Python
([Trust model](SECURITY.md#trust-model)). What protects the server is its own
`--trust-workflows` flag, off by default: leave it off on any server an MCP
client can reach.

## Client time limits

A client cuts a tool call it has waited on too long, and two Claude Code
limits decide how long that is:

| Limit | Default | What resets or raises it |
| --- | --- | --- |
| `CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT` (idle) | 5 min on an HTTP server, 30 min on stdio | Any progress notification for the call resets it |
| `MCP_TOOL_TIMEOUT` (whole call) | about 28 h | Nothing: it caps the call however much progress arrives |

`wait_for_job`, and `run_workflow` with `wait_seconds`, report progress
while they block: at least every 15 s, and again when the job's phase or
denoise step moves, with a message like `generating (MiniMax-H3) step 2/3,
denoise 14/30, 6s since event`. The idle limit, the one a silent stretch
trips, therefore never fires during a wait. A caller that asked for no
progress (no `progressToken` on the request) is sent none, and the reply is
the same either way. Over `dw.serve --mcp` the reply arrives as an SSE
stream, so the progress reaches the client ahead of the result
([SERVER.md](SERVER.md)); a proxy in front must not buffer `/mcp`
([REMOTE.md](REMOTE.md)).

Measured with Claude Code 2.1.346, with neither timeout variable set (#1930):
it sends a `progressToken` on every tool call, over stdio and over a local
HTTP mount alike, so the heartbeat reaches it without configuration.

There is no 60 s per-request limit on HTTP. Measured with Claude Code
2.1.346 (#1907, stage B), neither timeout variable set, registered over HTTP
to a mount built as `dw.serve --mcp` builds `/mcp`, with no per-server
`timeout`: a tool call held 120 s while sending progress, and it returned.
The same call held with `"timeout": 1900000` in the registration, and a call
that sent no progress at all also held 120 s. So a cap
(`DW_MCP_MAX_WAIT_SECONDS`) up to the idle limit is safe over HTTP with no
client configuration, and the heartbeat carries it past that.

**When a wait is cut client-side anyway** ("operation timed out" before
`timeout_applied_seconds` elapsed), that client's own limit is under the
cap: an older Claude Code, another MCP client, or `MCP_TOOL_TIMEOUT` set
low. Call `wait_for_job` again: the job keeps running and the next call
picks it up. To stop the cuts, raise the client's limit: for Claude Code,
`MCP_TOOL_TIMEOUT` (milliseconds) or a per-server `timeout` in the
registration. `claude mcp add` has no flag for it, so register with
`claude mcp add-json dw '{"type":"http","url":"http://<host>:8765/mcp","headers":{"Authorization":"Bearer <token>"},"timeout":1900000}'`
(1 900 000 ms covers the 1800 s cap `init-env.sh` and the systemd unit write, plus a margin; a server with a larger
`DW_MCP_MAX_WAIT_SECONDS` needs a larger value).

## Known limits

- **Event history is bounded.** A finished job keeps its last 200 events
  (`MAX_PERSISTED_EVENTS`). A job from before event persistence returns an
  empty list with a `note`.
- **No video content type.** A video is seen as frames (`get_output_frames`)
  and heard as its track (`get_output_audio`); a whole clip over the 4MB
  budget is refused, so ask for an excerpt.
- **Files cross machines only by transport.** Over `dw.serve --mcp`,
  `upload_asset(file_path)` and `download_output` act on the GPU box, not the
  client. Send a client file with `upload_asset(content=..., asset_name=...)`
  (4MB cap) or give the workflow a URL; fetch results by their `url`.
- **Prompts are not per-workspace.** The prompt library is one library shared
  by every workspace, because `prompt:` is shared by reference.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `Failed to reconnect to dw: ENOENT` (or the client cannot start the server) | The client cannot find the command. Register the venv's **absolute** path to `dw-mcp` ([Use the absolute path](#use-the-absolute-path-to-dw-mcp)). A bare name works only when the client was launched from an activated venv |
| The server shows connected, but every tool fails | "Connected" means `dw-mcp` launched, not that the engine is reachable. Check `dw.serve` is running |
| "Cannot reach diffusers-workflow at …" | `dw.serve` is not running. Start it with `dw-serve` (or `python -m dw.serve`) |
| `dw-mcp` exits 2 at startup | A non-loopback `--url` with no token, the startup probe failed against a remote URL (unreachable, or the token was rejected with a 401), or `--interval` under 2. The reason is on stderr, prefixed `dw-mcp:` |
| The plugin's `dw` server shows failed in `/mcp` | No shim at `~/.local/share/diffusers-workflow/bin/dw-mcp`: `dw setup` was never run on this machine ([INSTALL.md](INSTALL.md#the-plugin-without-dw-setup)). On a machine without a local install, use `dw-remote` instead of `dw` ([REMOTE.md](REMOTE.md#the-skills-dw-remote)) |
| A config change has no effect | A running session holds the old config. Start a new session |
| It broke after rebuilding the venv | Re-run `pip install -e ".[server,mcp]"`. If the repo moved, re-register the new absolute path |
| A tool call times out | One API request exceeded `--timeout` (30 s); raise it. For a long job use `wait_for_job`, which returns at its cap rather than timing out |
| `run_workflow` or `rerun_job` refuses with a cost message | The `acknowledged_cost` gate. Confirm with the user and call again with `acknowledged_cost` bound to the plan (or `true`); a 409 means the run changed since the quote: re-validate, re-quote, pass the new plan. `rerun_job(restart_batch=true)` does not refuse: without the acknowledgement it answers the batch's preview instead |
