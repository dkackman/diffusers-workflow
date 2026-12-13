# dw-remote plugin

The [`dw` plugin](../dw/README.md)'s skills with no MCP server of its own, for a
machine that reaches a [diffusers-workflow](https://github.com/dkackman/diffusers-workflow)
server over HTTP and has no local install: a laptop driving a GPU box
([docs/REMOTE.md](../../docs/REMOTE.md)).

The `dw` plugin starts a stdio `dw` server that launches a local `dw-mcp`
(`dw setup` writes it). On a machine where setup never ran, that server fails
to start, and every session is told about the failure before any skill loads.
`dw-remote` ships the same skills and no server, so the only `dw` server is the
HTTP one you register:

```
claude mcp add --transport http dw http://<box>:8765/mcp \
  --header "Authorization: Bearer <token>" --scope user
```

Then install the plugin, from inside a session:

```
/plugin marketplace add dkackman/diffusers-workflow
/plugin install dw-remote@diffusers-workflow
```

Update it by refreshing the marketplace and reinstalling, then
`/reload-plugins` (or start a new session). Name `dw-remote`, never `dw`; from
a shell, `claude plugin update dw-remote@diffusers-workflow` does the same
after the refresh:

```
/plugin marketplace update diffusers-workflow
/plugin uninstall dw-remote@diffusers-workflow
/plugin install dw-remote@diffusers-workflow
```

**Pick one of `dw` and `dw-remote`.** `dw` is for the GPU box and any machine
with a local install (`dw setup` installs it); `dw-remote` is for everything
else. With both installed, `dw`'s failing server is back and each skill is
offered twice, once per plugin. If `dw` is already installed
on the laptop, uninstall it (`/plugin uninstall dw@diffusers-workflow`).

`skills` here is a relative symlink to `../dw/skills`, so the skills exist
once and the two plugins always carry the same ones, at the same version
(`scripts/release.sh` bumps both `plugin.json` files with the engine). Claude
Code follows the link when it copies the plugin into its cache.

**Windows:** git checks a symlink out as a small text file unless
`core.symlinks` is on (it needs Developer Mode or an elevated shell), and then
`dw-remote` arrives with no skills. A marketplace added from GitHub
(`dkackman/diffusers-workflow`) is cloned by Claude Code itself, so turn on
`git config --global core.symlinks true` before adding it.
