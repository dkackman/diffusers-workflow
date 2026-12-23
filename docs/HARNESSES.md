# Connecting an agent

How to connect an agent program (a "harness") to dw, one section each. Every one
needs the same three things:

1. **The tools.** `dw-mcp` over stdio on the machine that runs dw, or the
   server's `/mcp` over HTTP from another machine.
2. **The skills**, which carry each model family's rules. Claude gets them from
   the `dw` plugin, and the others from links in `~/.agents/skills`.
3. **Your notes.** Only Claude Code hears a note as you save it.

`dw setup` does the first two for most of them ([INSTALL.md](INSTALL.md#dw-setup)).
Start a new session afterwards: an open one does not see the change.

| Harness | `dw setup` registers it | Skills | Live notes |
| --- | --- | --- | --- |
| [Claude Code](#claude-code) | yes | the `dw` plugin | yes, with `dw agent` |
| [Claude Desktop and Cowork](#claude-desktop-and-cowork) | yes (macOS, Windows) | the `dw` plugin, added by hand | no |
| [Codex CLI](#codex-cli) | yes | linked by setup (not on Windows) | no |
| [Hermes Agent](#hermes-agent) | yes (macOS, Linux) | linked by setup, plus one config line | no |
| [Gemini CLI](#gemini-cli) | yes (macOS, Linux) | linked by setup | no |
| [Cursor](#cursor) | yes (macOS, Linux) | not checked; use the agent rules | no |
| [OpenCode](#opencode) | no | reads `~/.agents/skills` | no |
| [VS Code (Copilot)](#vs-code-copilot) | no | by hand | no |

**What has been tested.** Claude Code with the plugin is the tested path, and
composing to the family rules is supported only there. Three others were tried once
each against a CUDA server on 2026-12-23, from macOS:

- **Hermes Agent 1.0.8 and Codex CLI 0.180.0** each planned and validated a
  MiniMax H3 dialogue shot to the skill's settings, and each ran one image and
  described the result correctly.
- **OpenCode 2.4.5** connected and listed the skills. No session was run in it.

The rest follows each product's own documentation (read December 2026). A Claude
session without the skills found, ran and checked catalog work, but broke family
rules such as H3's dialogue settings and verbatim voices, so give your agent the
skills or the rules below.

## Set up in five steps

1. **Install the agent and run it once**, so its config folder exists. `dw setup`
   skips an agent whose folder is missing.
2. **Connect the tools.**
   - *dw runs on this machine:* run `dw setup` (from a checkout, `venv/bin/dw setup`).
     It registers every agent it finds that the table marks "yes".
   - *dw runs on another machine:* add the remote entry from your agent's section by
     hand. `dw setup` writes only entries for a server on the same machine.
3. **Give it the skills.** With a local dw, setup has linked them for Codex CLI,
   Gemini CLI and Hermes Agent. With a remote one, or for OpenCode,
   [link them by hand](#the-skills-in-agentsskills). Hermes also needs
   [one config line](#hermes-agent).
4. **Start a new session.** An open one does not see the change.
5. **Check it**, first from the shell and then by asking the agent to "check the dw
   server's health and list its workflows", which costs no GPU time:

| Agent | Tools | Skills |
| --- | --- | --- |
| Claude Code | `claude mcp list`, or `/mcp` in a session | `/plugin` in a session |
| Codex CLI | `codex mcp list` (shows the entry, not whether it connects) | ask it which dw skills it has |
| Hermes Agent | `hermes mcp test dw` | `hermes skills list` |
| OpenCode | `opencode mcp list` | ask it which dw skills it has |

There are 12 dw skills. For an agent not listed, ask it.

**If the token is in an environment variable**, the agent must be started where that
variable is set. A desktop app opened from the Dock or a menu does not read your shell
profile, so it may fail to sign in where the same agent works in a terminal.

## Without the skills

Ask the agent to read `get_guide("agent-rules")` before it composes. That guide
holds the hard rules for FLUX 3 Klein, MiniMax H3, long pieces and choosing a
model. It has no section for LTX-2.5, Kandinsky 6, MiniMax Music 3 or
MiniMax-H3-Image, whose rules are only in the skills.

## The skills in `~/.agents/skills`

When `dw setup` registers Codex CLI, Gemini CLI or Hermes Agent, it links each dw
skill into `~/.agents/skills`. The links point at the skills that came with that
dw, so updating dw updates them. A skill of the same name that setup did not put
there is left alone and named in the output, and `dw setup --uninstall` removes
only setup's links. Each later run of setup, **Update dw** in the web UI included,
puts back a link you deleted.

To link them by hand, find the folder that holds them:

| Install | Skills folder |
| --- | --- |
| One-line install, macOS and Linux | `~/.local/share/diffusers-workflow/venv/lib/python3.*/site-packages/dw/skills` |
| One-line install, Windows | `%LOCALAPPDATA%\diffusers-workflow\venv\Lib\site-packages\dw\skills` |
| Checkout | `<checkout>/plugins/dw/skills` |

A machine with no dw of its own needs a checkout for the skills alone:
`git clone --depth 1 https://github.com/dkackman/diffusers-workflow`. Then:

```bash
mkdir -p ~/.agents/skills
ln -s /absolute/path/to/the/skills/folder/* ~/.agents/skills/
```

Links into a checkout follow it: switching its branch changes the skills your agents
read, and moving or deleting it breaks them.

On Windows setup links nothing, because a symlink needs a privilege most accounts
lack. Copy the folders instead, and copy them again after each update:

```powershell
New-Item -ItemType Directory -Force "$HOME\.agents\skills" | Out-Null
Copy-Item -Recurse -Force "C:\path\to\the\skills\folder\*" "$HOME\.agents\skills\"
```

## Notes without the channel

The [notes channel](MCP.md#the-notes-channel) needs Claude Code. In any other
harness a note you save in the web UI waits until the agent next reads the plan,
so tell it: *"Before each new job, call `get_request` and act on any new notes."*

## What to register

**On the machine that runs dw**, register the absolute path of `dw-mcp`, never the
bare name ([why](MCP.md#use-the-absolute-path-to-dw-mcp)):

| Install | Path |
| --- | --- |
| One-line install, macOS and Linux | `~/.local/share/diffusers-workflow/venv/bin/dw-mcp`, written out in full |
| One-line install, Windows | `%LOCALAPPDATA%\diffusers-workflow\venv\Scripts\dw-mcp.exe`, written out in full |
| Checkout | `<checkout>/venv/bin/dw-mcp` |

`dw-mcp` reads `DW_MCP_URL`, `DW_API_TOKEN` and `DW_MCP_WORKSPACE`, or takes
`--url`, `--token` and `--workspace`. Many harnesses pass a server only the
variables its entry names, so if your dw server uses a token, put it in the entry.

**From another machine**, start the server with `--mcp` and a token
([REMOTE.md](REMOTE.md)) and register `http://<box>:8765/mcp` with an
`Authorization: Bearer <token>` header. Nothing from this repository is needed on
that machine except the skills. Generated files under `/outputs`, `/inputs` and
`/exports` need no token; step 7 of [The loop](WORKFLOW_GUIDE.md#the-loop) fetches
them.

## Claude Code

`dw setup` installs the plugin, whose `dw` server is the tool registration, and
adds the notes channel. From a checkout: `venv/bin/dw setup --no-service
--no-desktop`. Start it with `dw agent` to hear notes as you save them.

By hand, for a host without the plugin or a server elsewhere:

```bash
claude mcp add dw -- /absolute/path/to/venv/bin/dw-mcp
claude mcp add dw -- /absolute/path/to/venv/bin/dw-mcp --url http://127.0.0.1:8791   # its flags go after --
claude mcp add --transport http dw http://<box>:8765/mcp \
  --header "Authorization: Bearer <token>"                                           # a remote server
```

Pick the scope with `-s`:

| Scope | Stored in | Use when |
| --- | --- | --- |
| `local` (default) | `~/.claude.json`, keyed to this project | Just you, just this checkout |
| `user` | `~/.claude.json`, global | Every project. The absolute path makes this work |
| `project` | `.mcp.json`, **committed to the repo** | Every clone gets it. An absolute path is machine-specific and will not port |

Beside the plugin, a hand-added `dw` duplicates its tools; setup reports one and
never removes it. A machine with no local install adds the `dw-remote` plugin for
the skills ([REMOTE.md](REMOTE.md#the-skills-dw-remote)).

The plugin's server needs the shim `dw setup` writes. On a machine that has the
plugin but never ran setup it fails to start;
[INSTALL.md](INSTALL.md#the-plugin-without-dw-setup) gives the ways out.

## Claude Desktop and Cowork

Desktop chat takes its tools from `mcpServers.dw` in `claude_desktop_config.json`
and ignores a plugin's server. Cowork uses the plugin's server. `dw setup` writes
the entry on macOS and Windows and prints the steps to add the plugin, which is
done by hand ([INSTALL.md](INSTALL.md#which-claude-uses-what)). The entry by hand:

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

An `"env"` object beside `"command"` can set `DW_MCP_URL` or `DW_API_TOKEN`.

Each release also carries `dw-mcp-<version>.mcpb`, a double-click install of the
MCP server alone (also listed in the MCP Registry as `io.github.dkackman/dw`, once
the maintainer switches publishing on). It asks for the server URL and an optional
token. It is run with `uv run --frozen` from the lock made at release; whether
Desktop honours the lock is unverified.

## Codex CLI

`dw setup` appends this to `$CODEX_HOME/config.toml`, else `~/.codex/config.toml`,
when that directory exists, and links the skills:

```toml
# added by dw setup
[mcp_servers.dw]
command = '/absolute/path/to/venv/bin/dw-mcp'
args = []
```

The path is a TOML literal string (single quotes), so a Windows path needs no
escaping. Setup never rewrites the file: it keeps every existing byte, and refuses,
printing the block to paste, a file that would not parse with the block added. A
`[mcp_servers.dw]` table you wrote is left alone, and an edited block counts as
yours, so `--uninstall` leaves it. Add any of these under the table:

- **Approval.** `default_tools_approval_mode = "writes"` asks you before any tool
  that is not marked read-only.
- **Timeouts.** Codex stops a tool call after 60 seconds by default, and
  `wait_for_job` waits at most 55, so the defaults fit. If you raise
  `DW_MCP_MAX_WAIT_SECONDS`, raise `tool_timeout_sec` above it.
- **A token.** `env = { DW_API_TOKEN = "<token>" }`.

In the version tried, Codex's `debug prompt-input` listed skills by name and path
without their descriptions. It still opened `minimax-h3` for a request that named
MiniMax H3; for a picture naming no model it read the agent rules instead. To be
sure of a skill, name it in your request.

A remote server, with the token in your environment:

```toml
[mcp_servers.dw]
url = "http://<box>:8765/mcp"
bearer_token_env_var = "DW_API_TOKEN"
```

## Hermes Agent

`dw setup` adds this to `$HERMES_HOME/config.yaml`, else `~/.hermes/config.yaml`,
when that directory exists (macOS and Linux; Hermes's docs give no Windows path).
It goes under the `mcp_servers:` you have, or in a new one at the end of the file:

```yaml
mcp_servers:
  # added by dw setup
  dw:
    command: '/absolute/path/to/venv/bin/dw-mcp'
    args: []
```

The rest of the file keeps its text and comments. Setup refuses, printing the entry
to paste, a file where the result would not be the same config plus dw, such as one
with servers in an inline `mcp_servers: {...}` (an empty `{}` or `~` is opened into a
block). Servers you add beside `dw` stay when `--uninstall` removes it. If Hermes has
since rewritten the file, `--uninstall` leaves it alone and says to run
`hermes mcp remove dw`. A run with a different `HERMES_HOME` (or `CODEX_HOME`) adds
`dw` there too, keeps the earlier record, and `--uninstall` removes both.

**Turn the skills on.** Hermes reads `~/.agents/skills` only when it is listed.
Setup links the skills and tells you when this is missing, but does not edit your
`skills:` section:

```yaml
skills:
  external_dirs:
    - ~/.agents/skills
```

By default Hermes shows its model only the first 60 characters of a skill's
description. Each dw skill opens with a sentence that fits, so you need not change
that; to show more, set `index_desc_limit` (up to 1024) under `skills:`.

- **Use a model that can see images.** Hermes attaches an image result only for one
  that can; a text-only model gets a file path and cannot judge its own renders.
  Hermes's docs do not say what happens to an audio result.
- **A token.** Hermes passes a server only a basic environment plus what the entry
  names, so add `env:` with `DW_API_TOKEN: "${DW_API_TOKEN}"` to the entry and keep
  the value in `~/.hermes/.env`.
- **Reload** with `/reload-mcp` in an open chat.

A remote server:

```yaml
mcp_servers:
  dw:
    url: "http://<box>:8765/mcp"
    headers:
      Authorization: "Bearer ${DW_API_TOKEN}"
```

## Gemini CLI

`dw setup` merges the JSON entry shown under
[Claude Desktop](#claude-desktop-and-cowork) into `~/.gemini/settings.json` when
that directory exists, and links the skills. On Windows add the entry by hand. A
file with comments is refused, with the entry to paste.

Gemini CLI removes variables whose names look like secrets (`*TOKEN*` among them)
from a server's environment, so name `DW_API_TOKEN` in the entry's `"env"`. A
remote server is `"httpUrl": "http://<box>:8765/mcp"` with a `"headers"` object
instead of `"command"`.

Its documentation says Antigravity CLI replaced it in June 2026. dw has not been
checked against Antigravity CLI.

## Cursor

`dw setup` merges this into `~/.cursor/mcp.json` when that directory exists (macOS
and Linux; on Windows add it by hand). A file with comments is refused, with the
entry to paste.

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

Setup does not link the skills for Cursor alone, because whether it reads
`~/.agents/skills` has not been checked: use [the agent rules](#without-the-skills).

## OpenCode

Add this to your `opencode.json`. `command` is one list, and the servers sit under
`mcp.servers`:

```json
{
  "mcp": {
    "servers": {
      "dw": {
        "type": "local",
        "command": ["/absolute/path/to/venv/bin/dw-mcp"]
      }
    }
  }
}
```

A remote server is `"type": "remote"` with `"url"`, `"oauth": false` and
`"headers": {"Authorization": "Bearer {env:DW_API_TOKEN}"}`. OpenCode reads
`~/.agents/skills`, so [link the skills](#the-skills-in-agentsskills) there. For a
few seconds after its server starts, `opencode mcp list` can say that no servers are
configured; run it again.

## VS Code (Copilot)

Add this to `~/.copilot/mcp-config.json`, which Copilot CLI reads too. VS Code can
also read `.mcp.json` at a workspace's root, a setting its docs call experimental.

```json
{
  "mcpServers": {
    "dw": {
      "type": "stdio",
      "command": "/absolute/path/to/venv/bin/dw-mcp",
      "args": [],
      "tools": ["*"]
    }
  }
}
```

A remote server is `"type": "http"` with `"url"` and `"headers"`. Copilot's personal
skills are in `~/.copilot/skills`, not `~/.agents/skills`: link or copy the dw
skills there.

## Any other MCP host

Register `dw-mcp` over stdio, or the server's `/mcp` over HTTP, in the host's own
format. Then check three things:

- **Its tool-call limit is above 55 seconds**, the longest `wait_for_job` waits, or
  set `DW_MCP_MAX_WAIT_SECONDS` below the limit.
- **It passes image results to the model.** Without them the agent cannot look at
  what it made.
- **It can read the skills**, or the agent reads `get_guide("agent-rules")` first.

## Check the connection

Step 5 of [the setup](#set-up-in-five-steps) has a check for each agent. If one
fails, [Verify the setup](MCP.md#verify-the-setup) finds which part
is wrong.
