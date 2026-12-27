# Using dw from another machine

`dw.serve` runs on the machine with the GPU; a browser and Claude Code on
your laptop use it over the network. Nothing is installed on the laptop.

`dw setup` ([INSTALL.md](INSTALL.md)) connects Claude on the machine it runs on
only, for now; the laptop side below is by hand. The laptop's plugin is
`dw-remote`, not `dw` ([below](#the-skills-dw-remote)).

## On the GPU box

1. Install as usual (`git clone https://github.com/dkackman/diffusers-workflow.git`,
   `cd diffusers-workflow`, `bash ./install.sh`). Or run the container
   ([DOCKER.md](DOCKER.md), with `DW_BIND=0.0.0.0`): it makes the token and
   serves MCP for you, so skip to step 4.
2. Make a token: `openssl rand -hex 32`. It is the only thing between "on
   your network" and "can run workflows on your GPU".
3. Run it bound to the network, with the token, with MCP:

       DW_API_TOKEN=<token> dw-serve --host 0.0.0.0 --mcp

   `--mcp` on a non-loopback bind with no token is refused (exit 2): an MCP
   endpoint can author and run workflows and has no token-entry page in
   front of it. Without `--mcp`, a non-loopback bind with no token only logs
   a warning.

   To keep it running across logouts and reboots, use the systemd unit in
   `contrib/systemd` (its README).
4. Open port 8765 in the box's firewall for your LAN only (for example
   `sudo ufw allow from 192.168.1.0/24 to any port 8765`).

Never pass `--trust-workflows` on a server other machines can reach: it lets
any workflow, including one an agent wrote, execute arbitrary Python. See
[SECURITY.md](SECURITY.md#trust-model).

Check it from the laptop:

    curl http://<box>:8765/api/health -H "Authorization: Bearer <token>"
    {"status":"ok","version":"…","hostname":"gpu-box","device":"cuda","mcp":true,…}

`hostname` and `device` say which machine answered.

### URLs handed to a person

`export_job`, `list_gallery` and the upload and asset routes return paths
relative to the server (`/exports/job-1.zip`): right for a browser already
pointed at the box, useless to someone who is not. Set `DW_PUBLIC_URL` (or
the `public_url` setting) to the server's origin and those responses add
`absolute_url` / `absolute_zip_url` built from it:

    DW_API_TOKEN=<token> DW_PUBLIC_URL=https://dw.example.com dw-serve --host 0.0.0.0 --mcp

Nothing guesses the origin from request headers, so an unconfigured server
omits the field. The export zip, like `/outputs` and `/inputs`, needs no
token, so an agent with HTTP fetches `export_job`'s `open_url`
itself, prefixing a relative one with the address it reaches the server at.

## Browser

Open `http://<box>:8765`. Click the key icon in the header and paste the
token once; it is kept in the browser's `localStorage` and sent with every
request. On a network bind the Server → Connect page shows the server's
addresses and the `claude mcp add` line (with the token header only when a
token is required), ready to copy. On a loopback bind read from a page on
another hostname (the reverse proxy below, or a tunnel), it builds both from
the address the page was loaded from and advises no rebind; read on the box
itself, it shows neither and gives the restart command instead. The UI is compressed and cached,
and a reload after an upgrade picks up the new version.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/ui-connect-dark.png">
  <img alt="Connect page, Connect from another machine: an address picker, the browser URL, and the claude mcp add line for that address with a token placeholder" src="img/ui-connect.png">
</picture>

## Claude Code, no local install

    claude mcp add --transport http dw http://<box>:8765/mcp \
      --header "Authorization: Bearer <token>"

Start a new Claude Code session; `/mcp` should list `dw` as connected. Add
`--scope user` to have it in every project.

### The skills: `dw-remote`

This section is for Claude Code. For Codex CLI, Hermes Agent and others, see
[Connecting an agent](HARNESSES.md#set-up-in-five-steps).

The composition skills come from a plugin. On the laptop install `dw-remote`,
not `dw`: it carries the same skills and no MCP server, so the HTTP `dw` above
is the only one. The `dw` plugin starts its own stdio server, which launches a
local `dw-mcp` the laptop does not have; that server fails in every session,
and Claude Code tells the agent so before any skill loads.

```
/plugin marketplace add dkackman/diffusers-workflow
/plugin install dw-remote@diffusers-workflow
```

To update it, run `/plugin marketplace update diffusers-workflow`,
`/plugin uninstall dw-remote@diffusers-workflow` and
`/plugin install dw-remote@diffusers-workflow`, then `/reload-plugins`.

If `dw` is already installed there, uninstall it
(`/plugin uninstall dw@diffusers-workflow`): with both, its failed server is
back. Pick one of the two (`plugins/dw-remote/README.md` in the repository,
which also covers the Windows symlink limit).

`/mcp` and `/mcp/` are both answered, and both take the token only as an
`Authorization: Bearer` header; the `?token=` allowance a few browser GET
routes have does not extend to `/mcp`.

What differs from the local stdio setup:

- `download_output` writes on the GPU box, where the MCP server runs, so an
  omitted destination is refused rather than dropped in the workspace root
  where nothing on your laptop would find it. Pass an explicit
  destination inside the workspace, use `get_output_image` /
  `get_output_text` to see a result, or open
  `http://<box>:8765/outputs/<name>` in the browser.
- `upload_asset(file_path)` reads on the GPU box too, so a path on your laptop
  is refused. When the agent should read and write files on the laptop, use
  the stdio setup below instead.
- Each tool call is a plain HTTP request; there is no subprocess to restart.
- The mounted MCP server is one client shared by every agent connected to
  the box, so `use_workspace` (or `create_workspace(use=true)`) moves the
  workspace for all of them. When two agents share a box, pass
  `workspace=` on each call that takes it (`validate_workflow`,
  `run_workflow`, most read and media tools) instead of relying on the
  session pin.

## Claude Code with a local install (stdio)

If the laptop also has `dw` installed, the stdio server works against a
remote box too. It is the better choice when you have it: `upload_asset` and
`download_output` then read and write the laptop's own files.

    claude mcp add dw -- /path/to/venv/bin/dw-mcp \
      --url http://<box>:8765 --token <token>

`dw-mcp` refuses to start (exit 2) against a non-loopback URL without a
token. At startup it makes one `GET /api/health`, so a wrong URL or token is
reported once instead of as a 401 on every tool call: against a remote URL a
failed probe is fatal, against a loopback URL it only warns (the server may
not be up yet). `--no-probe` skips it.

## Beyond your LAN

Everything above is plaintext HTTP: the token and every prompt and result
are readable on the network path. **Do not port-forward 8765 on your
router.** Two ways to reach the box from outside:

**Tailscale (or another WireGuard overlay)**, the recommended option. Install
it on the box and the laptop and use the box's Tailscale IP or MagicDNS name
in every URL above. Traffic is encrypted end to end with no certificates to
manage, and `dw-serve` can bind to the Tailscale interface
(`--host 100.x.y.z`) rather than `0.0.0.0`.

**A TLS-terminating reverse proxy.** Bind `dw-serve` to loopback and put
Caddy in front of it with a real hostname:

    # /etc/caddy/Caddyfile
    dw.example.com {
        reverse_proxy 127.0.0.1:8765
    }

Caddy obtains and renews the certificate. Use `https://dw.example.com` (no
port) in every URL above. The Origin and Host checks work unchanged because
Caddy forwards `Host` as-is; nginx works the same way with `proxy_pass`,
`proxy_set_header Host $host;` and your own certificate.

The proxy must not buffer `/mcp`: it answers as a Server-Sent Events stream,
and a long `wait_for_job` sends a progress heartbeat on it that keeps the
client's idle limit from cutting the call
([MCP.md](MCP.md#client-time-limits)). A proxy that holds the stream until it
ends delivers the heartbeat too late. Caddy streams it as-is; nginx needs
`proxy_buffering off;` in the location that serves `/mcp`.

Either way the token is still the only authentication: a proxy or a VPN
protects the transport, not the door. A token holder can do anything the API
does, including deleting outputs, models and dw's disk caches.

## What is not here

- TLS inside `dw-serve` itself: a reverse proxy does it better.
- More than one token, or users: one shared secret, deliberately
  ([SERVER.md](SERVER.md#authentication)).
