# Releasing

## Cutting a release

A release is a `v<semver>` tag on `master`. CI builds and publishes it.

Before merging `develop` into `master`, get `scripts/preflight.sh` passing. It runs the real-model integration tests (`pytest -m integration`), which CI cannot run, and the UI's full `npm run preflight` (see [TESTING.md](TESTING.md)).

```bash
scripts/release.sh 0.38.0
scripts/release.sh 0.38.0-alpha.1 "UI front end"   # optional tag message
scripts/release.sh 0.38.0 --next 0.39.0-alpha.1     # and reopen develop
```

`scripts/release.sh`, run on `master` with the venv active:

1. Refuses a malformed version, a branch other than `master`, an existing tag, or staged changes. Unstaged changes elsewhere are fine; the release commit is path-limited.
2. Runs `pytest -m integration -n0` against the working tree, and refuses when they fail or when the machine has no CUDA or MPS device (there they would skip and pass having run nothing).
3. Sets the version in `pyproject.toml` (the single source; `dw.__version__` reads it at run time) and in `plugins/dw/.claude-plugin/plugin.json` (`tests/test_plugin_skills.py` holds them equal), commits those two files as `release <version>`, and pushes `master`.
4. Tags the bump commit `v<version>` (annotated with the message, default `release <version>`) and pushes the tag.
5. With `--next <version>`: in a temporary detached worktree, merges `master` into `develop` (a fast-forward when nothing landed there since the release PR), sets `<version>` in the same two files, commits `chore: open <version> on develop` and pushes `develop`. It works while `develop` is checked out elsewhere. Without `--next`, do this by hand, or `develop` keeps reporting the previous pre-release.

By hand, the equivalent of steps 3-4 is:

```bash
# Set version = "0.38.0" in pyproject.toml and plugins/dw/.claude-plugin/plugin.json
git commit -m "release 0.38.0" -- pyproject.toml plugins/dw/.claude-plugin/plugin.json
git tag -a v0.38.0 -m "release 0.38.0"
git push origin master v0.38.0
```

### What CI does with the tag

`.github/workflows/ci.yml` runs on `v<semver>` tags:

- **backend** and **ui**: the same checks as on every push.
- **wheel** (after both): `scripts/build_dist.sh` builds the SPA, copies it into `dw/server/ui`, copies `docs/*.md` into `dw/docs` (the guides an installed server serves), the example catalog into `dw/examples` and the plugin's skills into `dw/skills` (what `dw setup` links for other agents), and runs `python -m build`. It uploads the wheel and sdist as an artifact. It then builds the MCP bundle, `dw-mcp-<version>.mcpb` (`python scripts/build_mcpb.py --out dist/`: `dw_mcp` alone with a `uv lock`, packed by `node_modules/.bin/mcpb`, which a root `npm ci` installs from the committed `package.json` and `package-lock.json`: `@anthropic-ai/mcpb` pinned exactly, with every transitive package locked. Run `npm ci` at the repo root before building the bundle locally; the script stops and says so when the binary is missing), smoke-tests it by unpacking it and running `uv run --frozen ... python -m dw_mcp --help`, and uploads it as a second artifact.
- **tag-check**: fails unless the tag is `v` + semver and equals the `pyproject.toml` version; pypi and release both wait on it.
- **release** (after wheel and pypi): copies `dw/install_scripts/bootstrap.sh` and `bootstrap.ps1` beside the wheel, sdist and bundle, stamps the tag's version into both copies (`scripts/stamp_bootstrap.py` sets the default `VERSION` / `-Version`, and fails the job unless each placeholder line is stamped exactly once, so a script fetched from `releases/download/vX/` installs `X`), writes `SHA256SUMS` over all of them, and creates a GitHub release named after the tag, with auto-generated notes and every file attached. The README's one-liners fetch `releases/latest/download/bootstrap.sh` (or `.ps1`), so a published release is what new installs and the **Update dw** command run. A tag with a pre-release part (`v0.38.0-rc1`) is marked as a pre-release.
- **mcp-registry** (after release): renders `server.json` from the bundle (`registryType: "mcpb"`, the release-asset URL, `fileSha256`), installs the pinned, checksum-verified `mcp-publisher`, logs in with `mcp-publisher login github-oidc` and publishes `io.github.dkackman/dw` to the [MCP Registry](https://registry.modelcontextprotocol.io). The registry is in preview, so the job is `continue-on-error`: a failed publish does not fail the release; re-run the job. The job runs only when the repository variable `MCP_REGISTRY_PUBLISH` is `true`, so nothing is listed until the bundle is known to work. One-time setup: confirm that Claude Desktop installs and runs the release's `dw-mcp-<version>.mcpb` (double-click it), then set the variable (Settings > Secrets and variables > Actions > Variables, or `gh variable set MCP_REGISTRY_PUBLISH --body true`). Nothing else is stored: the `io.github.dkackman` namespace comes from the GitHub OIDC login of a workflow in a `dkackman` repository, and the job's `id-token: write` permission is all it needs. To move `mcp-publisher` or `mcpb`, change the pinned tag and sha256 in `ci.yml` or the `@anthropic-ai/mcpb` pin in the root `package.json` (then `npm install --package-lock-only` to refresh `package-lock.json`, and commit both).
- **pypi** (after wheel and the tag check, before release, so the release's one-line install never points at a version PyPI does not have yet): publishes the same artifacts to PyPI by [trusted publishing](https://docs.pypi.org/trusted-publishers/) (OIDC; no token is stored). One-time setup on pypi.org under *Publishing*: a trusted publisher for project `diffusers-workflow`, owner `dkackman`, repository `diffusers-workflow`, workflow `ci.yml`, environment `pypi` (a pending publisher before the first release). A pre-release needs `pip install --pre`.
- **docker** (after release): builds `docker/Dockerfile`, starts the image on the CPU runner and waits for `/api/health`, then pushes `dkackman/diffusers-workflow:<version>` to Docker Hub. A release also moves `latest`; a pre-release does not. One-time setup: the public Docker Hub repository `dkackman/diffusers-workflow`, a read/write access token, and a GitHub environment `dockerhub` holding it as secret `DOCKERHUB_TOKEN`. A failed push leaves the GitHub release and PyPI as they are; re-run the job.

Python packaging normalizes a semver pre-release, so `0.38.0-alpha.1` builds a wheel named `0.38.0a1`. The tag, `pyproject.toml` and the GitHub release keep the semver form.

To build artifacts without releasing, run CI by hand (`workflow_dispatch`); the wheel job uploads `dist/*`.

A PyPI install gets released `diffusers`, which may lag the newest pipelines; install `git+https://github.com/huggingface/diffusers` on top.

## Unreleased

GitHub generates notes from commits at tag time. The sections below are the hand-written notes: the newest is drafted at release prep and pasted into the GitHub release body once the tag has published (`gh release edit v<version> --notes-file ...`). Items a branch's author wants the next note to name go in a new section at the top.

### 0.30.0

On Linux, dw now sets `NUMPY_MADVISE_HUGEPAGE=0` unless you have set it yourself.
On a host with transparent huge page `defrag=madvise`, numpy's request for huge
pages could hold up video decode and save for minutes. Set `NUMPY_MADVISE_HUGEPAGE=1`
to keep the old behavior. macOS and Windows are unchanged.

dw now sets `IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1` unless you have set it yourself.
With anyio 4.17, starting ffmpeg could freeze and hang the read or write of a
video for good; it was seen in the test suite, not on a server. On Linux and
macOS, Ctrl-C in a terminal now reaches ffmpeg as well as dw.

- **`templates/interpolate-frames` takes your clip.** It used to generate a
  video with Mochi, which diffusers 0.44 deprecates, and smooth that. It now
  smooths the clip given as `clip`; `prompt` and `seed` are gone. The result
  plays at the clip's own rate times `multiplier`, not always at 60 fps.
- **diffusers floor raised to 0.44.0** (was 0.43.0). The FasterCache step cache
  needs it: diffusers' pipelines now hand the cache its timestep, so dw no
  longer sets the callback that diffusers 0.45 removes. "Revert to a
  known-good release" now installs 0.44.0. A git build of diffusers from before
  2026-11-17 passes the floor but lacks this: update it before using FasterCache.
- **Border canvases no longer cut into the picture, and their sizes change.**
  `add_border_and_mask` and `add_border_and_mask_with_size` now round each side
  up to a multiple of 16. They used to round to the nearest 32, which could drop
  the picture's outer rows and columns: a 1000x1000 picture with no border came
  out at 992x992, and now comes out at 1008x1008. `templates/outpaint` and other
  workflows using these tasks may give a slightly different size than before.
- `add_border_and_mask` can extend a picture to a shape: `aspect` (`16:9`) picks
  the smallest canvas that holds it, centred. `fill` makes the border `black`
  (as before) or `grey`.
- `composite_masked` has `match_tone`: it corrects the generated image's tone to
  the source's before the paste, so a small shift in brightness or colour leaves
  no band at the join. It is off by default.
- `templates/flux3/outpaint` widens a picture to 16:9, another shape or by an
  amount per side, with FLUX 3 Klein and an outpaint LoRA, and keeps the original
  pixels. `templates/outpaint` (FLUX.1 Fill) stays for describing the new area in
  a prompt.
- Opening a workflow or prompt file the server cannot read, and running a job whose
  stored prompt is broken, now name the file or the `prompt:` reference in the error
  instead of its full path on the server; the server log has the path. The Overview page no
  longer shows the workspace's folder.

### 0.29.0

<!-- Drafted from v0.28.0..develop at release prep (2026-12-28). Paste into the GitHub release body once the tag has published: gh release edit v0.29.0 --notes-file ... -->

This release adds more ways to finish a film without leaving dw: speed changes,
reversed clips, punch-ins, camera shake, timed captions and an actor over a new
background. An agent can now ask how long a running job has left. The web UI has a
new look, and workspaces can be sorted into folders. The multi-GPU hang listed as
a known issue in 0.28.0 is fixed. It also has a security fix.

**Security: please update if you run workflows from other people**

- Unless the server was started with `--trust-workflows`, a workflow may open files
  only in its own folder, the asset libraries and the output folder. 0.29.0 closes
  several ways a workflow could open a file somewhere else on the server. This is
  separate from the 0.28.1 security fix, so update from 0.28.1 too.

**Breaking and behaviour changes**

- **Untrusted workflows are held to their allowed folders in more places.** If one
  of yours is now refused, move the file it names into the asset library and use an
  `asset:` reference (for a model folder, move it there and give its full path), or
  start the server with `--trust-workflows` if you trust every workflow it runs. A
  server started that way behaves as before. No bundled workflow is affected as
  shipped; values you give one follow the same rules. What is refused:
  - a `from_single_file` checkpoint outside those folders, or named by a bare file
    name: use `asset:` or the full path. A `https://huggingface.co/...` file link
    still works; write that host in full, not `hf.co`;
  - a path outside those folders in any other pipeline or model-loading argument,
    such as `images`, or in `generate_speech`'s `voice_preset`;
  - a file or model outside those folders that an earlier step or a parent workflow
    names during the run. A child workflow in another folder cannot open its
    parent's files, so put a shared file in the asset library;
  - a model or file name that also exists in the folder the server runs in, when
    that folder is not an allowed one. Rename or move that copy;
  - `original_config`, and any `ip_adapter` key but `model_name`, `weight_name`,
    `subfolder`, `scale`, `image_encoder_folder` and `revision`;
  - a web link in a pipeline argument dw does not download itself, such as `images`
    or `audio`. Write an image as
    `{"media_type": "image", "location": "https://..."}`, or upload the file;
  - a list or an object as the `text` of `generate_speech` or the `prompt` of
    `text_generation` or `image_to_text`. Give plain text.
- **The MCP listings no longer give `root`.** `list_workflows`, `list_prompts`,
  `list_assets` and `list_loras` give each library's `origin` and `writable`. The
  HTTP listings are unchanged.
- **The 409 for a changed cost acknowledgement** no longer has `output_dir` in its
  plan, only `workspace`, as the validate plan already did.
- **Messages name files as you address them.** The Workflows, Prompts and Assets
  pages and both editors show locations relative to the workspace (`workflows/`,
  `prompts/`, `assets/`). A refused submit or rerun names the workflow, library or
  job, and a `base_dir` that cannot be used is quoted as it was sent. A script that
  matches the old text needs updating.
- **`validate_workflow` catches the wrong kind of file in one more place**: a
  file written as `{"location": ...}` for `remove_background` or `matte_video`, such
  as a clip given to `remove_background`.

**Tasks and templates**

- **Four effects for a finished clip.** `change_speed` (with its sound, keeping the
  pitch or not), `reverse_video`, `punch_in` (hard, or a slow push or pull) and
  `shake_video` (throughout, or a jolt at each impact). All run on the CPU, each
  with a template: `change-speed`, `reverse-clip`, `punch-in`, `camera-shake`.
- **An actor over a new background.** `templates/composite-video` mattes a clip and
  lays its subject over a still or another clip (`composite_video`), keeping the
  actor's own pixels and the clip's sound (#2248).
- **Timed captions.** `text_overlay` takes `captions`: a list of
  `{text, start, end}`, or a whole `transcribe_audio` result with timestamps
  (#2282).
- **Small, far-off faces in MiniMax H3 clips.** `templates/minimax/face-repair-ref`
  redraws one from a picture of the person and pastes back only the person.
  `paste_face_track` takes the two person mattes this uses (#2287, #2288).
- `templates/matte-video` has a price: about 0.4 minutes on an RTX 3090 for a
  5-second clip at 960x544. `templates/upscale-spandrel` says its default model,
  UltraSharp, is for non-commercial use only (#2267).

**Agents and MCP**

- **Time left on a running job.** `get_job` (`GET /api/jobs/{id}`) gives
  `progress.time_left`, measured from the job's own finished segments, list items or
  iterations. It is empty until the first one finishes, for a job with no repeated
  part, and while a pipeline step it cannot time yet is still ahead. The web UI does
  not show it yet (#2310).
- **Finish the film in dw.** The workflows guide has a new section, *Finishing in
  dw*: which template, task or tool does each job an agent would otherwise do with
  local ffmpeg. The MCP instructions, the agent rules and the LTX-2.5 and
  Kandinsky 6 skills point at it.
- `list_tasks` says what each task command does (`summaries`). Image processors are
  listed by name only.
- When the HTTP MCP endpoint refuses a path on your own machine, it names the setup
  that accepts one (`dw-mcp` over stdio). Asking for a model that is already
  downloading is still refused, but the message now gives that download's id (#2312).
- **Skills.** `script-to-video` also takes a story idea: it settles the idea in one
  sentence and checks that each shot earns its place, and you decide (#2274).
  `storyboard` says how to show time passing with one framing. `minimax-h3` can have
  a shot follow a rough grey clip rendered in your own Blender, as a last resort for
  an exact camera (#2089). `long-form` says how to make a separate sound file per
  track for an editor (#2297).

**Web UI**

- **A new look**, built on shadcn-svelte: black, white and grey, with colour kept for
  state. Jobs and Requests are tables, and there is a Help menu.
- **Workspace folders.** Drag a workspace in the sidebar onto a folder, or onto
  another workspace to make one, and out again; each row's menu does the same without
  a drag. Folders are kept on the server and move nothing on disk
  (`PATCH /api/workspace-folders`). The arrow keys walk the tree.
- Every page of a workspace says when it was last used. A workspace's `mtime`
  (`GET /api/workspaces?times=true`) now counts its requests ledger.

**Fixes**

- On a server with two or more cards, a job that needs more memory than is free no
  longer waits forever behind an idle worker (#2246).
- MiniMax H3's `refine_tiles` no longer fails on CUDA when its latents come from
  `encode_h3_latents` (#2295).
- LoRAs: `downloads_required` checks the revision a workflow pins (#2281). Several
  MiniMax H3 LoRA entries and the LMS latent upscaler have a new pin, because the old
  commit was removed from the Hub and could not be downloaded, and some entries have
  a corrected licence. `recommend_loras` no longer calls a whole repo rejected because
  of one entry (#2280).
- The warning for a floating-point WAV with samples above full scale no longer says
  the file itself is clipped. It still says playback will clip (#2301, #2302).
- A refused font says what a font can be (#2305), and a template run without its
  required media says which variable was left out (#2271).
- A step reused from the cache keeps its role in the job's list of files (#2272).
- `trim_video` of a joined clip keeps each shot's place in the soundtrack
  (`start_sample` and `num_samples` in `media.shots`). They used to come back empty
  (#2323).

**Coming from 0.28.0?** Both 0.28.1 fixes are in this release too, beside the
security fix above:

- **Security:** a workflow can no longer set `custom_generate`, `trust_remote_code`
  or `custom_pipeline` in the arguments of a pipeline step, unless the server was
  started with `--trust-workflows`.
- **Install:** dw asks for numba 0.67.0 or newer, so an install with an old uv (0.5)
  no longer fails.

### 0.28.1

<!-- Patch release on top of v0.28.0 (2026-12-28). Paste into the GitHub release body once the tag has published: gh release edit v0.28.1 --notes-file ... -->

A small release with one security fix and one install fix. Please update,
especially if other people can send workflows to your server, or you run workflow
files you did not write.

- **Security:** a workflow can no longer set `custom_generate`, `trust_remote_code`
  or `custom_pipeline` in the arguments of a pipeline step, unless the server was
  started with `--trust-workflows`. Tasks and model loading already refused them.
  `validate_workflow` names the key, and a run checks again before the call. No
  bundled workflow uses these keys.
- **Install:** dw now asks for numba 0.67.0 or newer. With numpy 2.6.0 out before a
  numba that supports it, an old uv (0.5) picked numba 0.53.1, which does not build
  on Python 3.12, and the install stopped with `Cannot install on Python version
  3.12`. Newer uv, and **Update dw**, were not affected. If your install stopped this
  way, run the install command again.

**To update,** press **Update dw** or run the install command again.

### 0.28.0

<!-- Drafted from v0.27.1..develop at release prep (2026-12-26). Paste into the GitHub release body once the tag has published: gh release edit v0.28.0 --notes-file ... -->

This release adds two pieces for finishing a film: `text_overlay` puts titles and
labels on a clip, and `templates/layer-sounds` lays sounds at chosen seconds over
a finished one. Joining long films takes far less memory, more bad inputs are
refused before a run starts, and Windows installs can update themselves again
after one manual step. It also fixes a low-severity security issue.

**Before you upgrade**

- **Windows, 0.27.1 or earlier: run the install command again once.** **Update
  dw** could not replace the running server, and it cannot deliver this fix to
  itself. After that it updates and restarts on its own (#2049).
- **Security (low):** over `dw.serve --mcp`, a refused `upload_asset`
  `file_path` or `download_output` `destination` named the server's directories,
  and could show whether a directory outside the workspace exists. It now quotes
  only the path that was sent. No file outside those directories was read or
  written (GHSA-32jh-rrcv-gmh3).

**Breaking and behaviour changes**

- **The `zoe_depth` image processor is removed.** It was already broken in 0.27.0
  and 0.27.1. Use `zoe`, which also gives a Zoe depth map, though not an
  identical picture. A workflow that names `zoe_depth` is refused with that
  replacement (#2201).
- **`validate_workflow` refuses more**, before any GPU time is spent:
  - a job too big for the card named in `device` (#2109);
  - a composed workflow whose child needs more host memory than the machine has.
    Only the child run directly used to be refused (#2148);
  - a reference file of the wrong kind, such as a picture given as a voice
    (#2164);
  - an explicit `null` for a required task argument (#2141);
  - a misspelled dotted dtype, such as `torch.bfloat61`.
- **Jobs made only of tasks now count toward host memory.** A big editing job can
  make the next job wait where the two used to start together and could run the
  machine out of memory (#2235).
  Known issue: on a server with two or more cards, a job that needs more memory
  than is free can keep waiting with nothing running. Cancel it, or restart the
  server (#2246).
- **`download_output` over `dw.serve --mcp`** looks for a relative `destination`
  folder in the workspace. It used to look in the directory the server was
  started from.
- **`export_job` writes into the job's own workspace**, so deleting the workspace
  removes its exports too (#2128).

**Tasks and templates**

- `text_overlay` draws a title, lower third or label over a still or a clip, with
  an optional band, a start and end time, and fades. A clip keeps its audio,
  frame rate and shots (#2140).
- `templates/layer-sounds` lays a list of sounds over a finished clip or cut, each
  at its own time and level, with an optional looped bed and separate picture and
  sound fades at the end. It runs on the CPU, and the clip keeps its length and
  shots (#2223).
- `dissolve_videos` joins frame by frame. A 37-shot film that peaked at 123 GB of
  memory and took 507 s peaked at 30 GB and took 78 s as a 36-shot rerun (#2233).
- `restore_to_source` keeps the source's shots, so an upscaled cut can still be
  checked at its joins (#2212). `interpolate_frames` with `refill` no longer
  changes the last frames before a cut (#2135).
- `check_script` reports a Whisper loop as `transcript_loop`, not as unscripted
  speech (#2138). `measure_lip_sync` reads a clip's own soundtrack when no audio
  is given (#2216).
- A clip that is silent on purpose no longer draws the near-silent warning after
  `apply_lut` or another frame-by-frame task (#2189), nor does a quiet one-frame
  tail (#2236).

**Estimates and the plan**

- A workflow with no `cost` of its own, whose default shape has only run warm, is
  estimated from the nearest shape this card did load for. It is marked `derived`
  and `low_confidence` (#2207).
- Past runs are pooled only with runs that have the same number of guides and
  length of video reference, so a cheap variant is no longer quoted at a dear
  one's price (#2217). A workflow with its own `cost` is never priced from
  another template's history (#2218).
- Six common editing tasks now have an estimate (#2222), and very small canvases
  are no longer quoted near zero (#2125).
- When a slow decode or save happened while the machine was stalled on memory, the
  warning says so, and the run is left out of later estimates (#2220).
- The experimental `keystone_face` anchor's face detector is listed in
  `downloads_required` and loads before the denoise loop (#1902).

**Agents and MCP**

- `get_output_audio(spectrogram=true)` returns a picture of the sound, so an agent
  that cannot play audio can see its tones, transients and noise. The route is
  `GET /api/gallery/{name}/spectrogram` (#2208).
- A value refused inside a `for_each` step names the entry field and the list
  variable it came from (#2227, #2178), and a wrong type for a list or object
  variable gets a plain message (#2188).
- `get_task` names a task's outputs and how to read them, and has a summary for
  every command (#2221, #2230).
- A cancelled download stops at once instead of finishing in the background
  (#2145). A review hold that was already used no longer comes back when its item
  is revised (#2130).
- Skills: how to bridge two finished clips with LTX, and that a keyframes clip can
  jump, dissolve or wipe between its stills (#2238, #2244); MiniMax H3 voice-only
  takes at 256x256 in under a third of the time (#2127); reword the prompt for
  variety on Z-Image Turbo, where a new seed changes little (#2199).

**Setup, web UI and hosts**

- `dw setup` handles four more Hermes Agent and Codex CLI cases, among them a
  config folder it cannot write and a changed `CODEX_HOME` or `HERMES_HOME`
  (#2115).
- The workflow editor marks a task's missing required argument (#2177).
- `templates/image-processors` no longer fails on Apple silicon after a
  speaker-comparison task has run in the same server (#2137).
- `deploy.sh` warns when a launchd-run server serves a different MCP wait cap from
  the one the deploy wants, and names the plist to edit (#2232).

### 0.27.1

<!-- Patch release on top of v0.27.0 (2026-12-24). Paste into the GitHub release body once the tag has published: gh release edit v0.27.1 --notes-file ... -->

This release has one fix: new installs get a torch that dw's picture preprocessors
can load on.

torch 2.16 (2026-12-17) removed `torch.jit.script`, which `controlnet_aux` needs
just to import. On torch 2.16 the preprocessors that dw runs through it, such as
depth, pose and line art, fail. dw now installs torch below 2.16 (#2194).

**Who is affected**

- Installs of 0.27.0 or earlier that have torch 2.16. On Linux that is a new
  install without a GPU, with a CUDA 12 driver, or made with plain `pip`.
- A Linux x86-64 install with a CUDA 13 driver gets torch 2.14.1, and macOS stays
  below 2.15, so neither is affected. Windows was not checked.

To see which torch you have, run `python -c "import torch; print(torch.__version__)"`
in dw's environment.

**What to do**

Run the install command again. In a source checkout, or to repair an environment by
hand, install `"torch<2.16" torchvision torchaudio` into it from the index it came
from (for a CPU-only install, add
`--index-url https://download.pytorch.org/whl/cpu`), then restart the server.

### 0.27.0

<!-- Drafted from v0.26.0..develop at release prep (2026-12-23). Paste into the GitHub release body once the tag has published: gh release edit v0.27.0 --notes-file ... -->

This release connects dw to agents other than Claude. `dw setup` registers Hermes
Agent, and Codex CLI, Gemini CLI and Hermes Agent now get the dw skills. Hermes
Agent 1.0.8 and Codex CLI 0.180.0 were each tried once on macOS against a CUDA
server: both validated a MiniMax H3 dialogue shot to the skill's settings and made
an image. Gemini CLI has not been tried, and OpenCode was only connected.

**To know before you use it**

- Hermes Agent reads the skills only once `~/.agents/skills` is listed under
  `skills.external_dirs` in its config. Setup says so but does not edit that list.
- On Windows, setup links no skills and does not register Hermes Agent.
  `HARNESSES.md` gives the steps by hand.
- If setup already registered Codex CLI or Gemini CLI, **Update dw** now also links
  the skills into `~/.agents/skills`. It never replaces a skill of yours, and
  `dw setup --uninstall` removes the links.

**What changed**

- `dw setup` registers Hermes Agent (`--clients hermes`; macOS and Linux) and
  links the dw skills into `~/.agents/skills` when it registers Codex CLI, Gemini
  CLI or Hermes Agent, so those agents get the model-family rules without the
  Claude plugin. The wheel now carries the skills.
- The MCP server's instructions name `get_guide("agent-rules")` in their first
  lines, inside the 512 characters Codex reads first.
- New guide, `HARNESSES.md` (`get_guide("harnesses")`): connecting each agent
  program to dw, on the same machine or another, with a check for each. The
  per-client setup in `MCP.md` moved there.
- Each skill's description opens with a short sentence of its own. Hermes shows its
  model only the first 60 characters, where the skills used to read alike, and it
  picked the wrong one for a picture request that named no model.

### 0.26.0

<!-- Drafted from v0.25.0..develop at release prep (2026-12-21). Paste into the GitHub release body once the tag has published: gh release edit v0.26.0 --notes-file ... -->

This release adds pieces for finishing a cut, and makes the Windows install
work from a clean machine. `matte_video` mattes a clip, `text_card` draws a
title card, `mix_audio` places each track at its own start time, and
`assemble-and-score` takes in and out points per shot (#2052, #2071, #2057,
#2070). On a server with several cards a job can be pinned to one, and is
priced for it (#2072, #2073). `remove_background` runs a new default model,
BEN3 (#2051). An output holding NaN or Inf is refused instead of being saved
(#2035, #2036). On Windows, setup says when the Visual C++ Redistributable is
missing and waits out a slow first start, and the plugin's server starts
(#2090).

**Before you upgrade**

- **Windows: Update dw from 0.25.0 may leave the server stopped.** The update
  is run by the 0.25.0 server, which has no relauncher. If the server does not
  come back, run `schtasks /Run /TN dw-serve` once. From 0.26.0 the server
  relaunches itself after an update and logs to `relaunch.log`; that has not
  been verified on a Windows machine (#2049).
- **Update the server before a client on another machine.** A 0.26.0 MCP client
  asks for a listing view that a 0.25.0 server refuses, so `list_workflows`
  with no filter fails with a 400 (#2009).

**Breaking and behaviour changes**

- **`remove_background` uses BEN3 by default**, not RMBG-2.0. Edges will
  differ. The first use downloads about 410 MB. BEN3 runs on CUDA or on the
  CPU, so on Apple silicon it runs on the CPU. Its code is MIT and its encoder
  carries the DINOv3 licence, which bars some fields of use
  (`docs/ATTRIBUTIONS.md`). `model_name: "rmbg-2.0"` restores the
  old model, which is CC BY-NC (#2051, #2025).
- **`remove_background` refuses a clip** and names `matte_video`, which takes
  one (#2052).
- **An output with NaN or Inf in it is refused** before it is saved, on the
  default image path too. They used to be saved
  (#2035, #2036).
- **`validate` refuses more:** `from_single_file` on a class with no
  single-file loader (#2046), stills of mixed sizes given to `stills_to_video`
  (#2079), and an unknown Bark `voice_preset`, naming the presets the model has
  (#2085). A declared component the modular pipeline has no place for is
  refused before its weights load (#2030).
- **`scripts/deploy.sh` caps a wait at 600 s**, down from 1800: the longest
  wait the transport was seen to survive (#2061).
- **New dependency: onnxruntime** (`onnxruntime-gpu` on x86-64 Linux and
  Windows, `onnxruntime` on macOS). Other platforms install it by hand to use
  BEN3 (#2051).
- **sdnq is no longer capped below 0.3.** A fresh install gets 0.3.1. One
  MiniMax-H3 int8 shot on a 3090 at one seed came out identical on 0.2.8 and
  0.3.1, with the same first-step time (15.7 and 15.8 s) and no autotune
  (#2003, #2093).

**Several cards, pricing and the plan**

- `run_workflow` and `validate_workflow` take `device`, one of the server's
  cards. The job waits for that card, a rerun keeps the pin, and the estimate
  is for that card (#2072, #2073). On a server with cards of different sizes,
  validate can pass a job pinned to a card too small for it; the submit then
  refuses it.
- A saved workflow with no runs and no curated `cost` of its own is priced
  from its pipeline's
  history and marked derived (#2060). A shape that has only run warm no longer
  reads as unknown (#2059).
- `plan.licenses` lists the model terms a run falls under. The MiniMax H3,
  H3-Image and Pika templates declare theirs (#2038, #2039).
- A Hub file named by a `from_single_file` URL is planned as one file of its
  repository, so a cached one is no longer listed as a download (#2045).

**Tasks and templates**

- `matte_video` and `templates/matte-video`: a grey matte of a clip (#2052).
- `text_card`: a title card as an image, with an optional font asset (#2071).
- `templates/room-bed` keeps a shot's voice and lays a leveled bed under it
  (#2077).
- `mix_audio` takes `offsets`, one start time per track (#2057).
- `assemble-and-score` takes in and out points per shot (#2070), and
  `trim_video` runs to the clip's end when `num_frames` is omitted (#2069).
- `stills_to_video` takes `width` and `height` (#2079). `fit_to_model` can fill
  with neutral grey (#2095).
- `minimax/image-to-video` exposes `hold_audio` (#2076) and `generate-speech`
  exposes `voice_preset` (#2081).

**LoRAs and components**

- A LoRA whose keys carry no component prefix loads by being re-keyed (#2032).
  The LoRA search says which formats a model family can load (#2043).
- A step can declare a component of a modular pipeline, such as a 4-bit
  transformer, and the stock one is not loaded beside it (#2030).
- Tensors passed to an on-demand component follow its weights to the device
  (#2027).

**Agents and MCP**

- `compare_outputs` tiles up to 16 stills in a grid (#2080).
- A `check_script` step's per-line summary is on its manifest entry, so reading
  the findings takes no second call (#2082).
- `set_request` adds one item or a list at one revision (#2084), and
  `get_workflow` takes `workspace` (#2047).
- The unfiltered `list_workflows` reply is shorter, to stay under 32 KB as the
  catalog grows (#2009).
- The storyboard skill times dialogue lines to boards (#2083), and the H3 skill
  carries the measured dialogue findings (#2067).

**Setup and docs**

- The Windows install command now saves `bootstrap.ps1` and runs it with
  `-File`. Defender flagged the piped form on a clean Windows 11 machine
  (#2104). Flags after the script reach `dw setup` (#2048).
- Setup waits up to 180 s for a first start and stops early if the server has
  exited (#2090). It says that Claude Code's plugin step needs git (#2091).
- The plugin's server starts on Windows, where `HOME` is not set.
- The README opens with an example and a table by modality.
  `workflows/README.md` lists the main workflows by goal, and `docs/MCP.md` and
  `docs/TASKS.md` open with a table of every tool and command. The screenshots
  are retaken (#2105).

### 0.25.0

<!-- Drafted from v0.24.0..develop at release prep (2026-12-17). Paste into the GitHub release body once the tag has published: gh release edit v0.25.0 --notes-file ... -->

This release makes a MiniMax-H3 shot on CUDA start sooner and quote closer
to what it costs. dw now pins SDNQ's Triton matmul, which removes a 4-7
minute autotune from a job's first step at each new sequence length, and an
H3 shot is priced per step from its frames and image references instead of
a guessed first-pass term (#1910, #1931, #2000). sdnq stays below 0.3 until
0.3.0 has had an end-to-end H3 run (#2003). `/mcp` now streams, so a long
`wait_for_job` shows progress at least every 15 s; a proxy in front of it
must not buffer (#1930). `dw setup` registers Cursor, Gemini CLI and Codex
CLI, and `dw-remote` carries the skills to a machine that reaches dw over
HTTP (#1985, #1986, #1928). The audio tasks can size a bed to another
track and gain or mute a region, and frame interpolation no longer blends
across a cut (#1972, #1973, #1941). New templates upscale a user's clip 2x
on Kandinsky 6, write music on ACE-Step 1.5 and set legible text on FLUX 3
Klein (#1936, #1953, #1960). On Apple silicon, a cold SDNQ quantize the
host cannot hold is refused at validate instead of running the host out of
memory (#1905).

**Breaking and behaviour changes**

- **`/mcp` answers in SSE** (`json_response` is dropped). `wait_for_job` and
  `run_workflow` stream a progress heartbeat at least every 15 s, so a proxy
  in front of `/mcp` must not buffer it (#1930).
- **A cold SDNQ quantize is refused on an Apple silicon host that cannot hold
  the unquantized weights**, at validate and at submit. The host-RAM gate sizes
  the load from safetensors headers and asks the loader what it quantizes and
  caches (#1905).
- **`audio-trim-fade` writes wav, not mp3** (#1912).
- **`interpolate_frames` no longer blends across a hard cut.** The gap at a cut
  holds the nearer real frame (#1941).
- **flux3 `image-edit` and multi-reference scale an oversized reference to a
  1024x1024 area** (a new `resize_area` task) and tile Klein's VAE encode
  (#1996).
- **A `per_step` price counts only image references that have a source.** A
  voice or video reference and an entry with no source are not counted (a
  video reference is priced by `video_reference_exponent` alone); an entry
  whose `reference_type` does not resolve still counts. `dialogue-short`'s
  `first_at_shape` term is retired (it was SDNQ's Triton autotune, which #1910
  pinned away), so its estimate drops (#1959, #2000). A call that counts no
  image reference and whose fitted step is zero or less at that size is priced
  at one reference, and `scaled` says so (#2004): a video-only list on
  `reference-to-video`'s own block was quoted at 4.1 min before, against 14.9
  min for an image-only list.
- **On CUDA, dw pins SDNQ's Triton matmul to one config** through the
  `SDNQ_TRITON_MM_*_LIST` variables, only when they are unset; an operator's
  own value wins. It removes a 4-7 minute autotune from a MiniMax-H3 job's
  first step at each new sequence length (#1910).
- **sdnq is capped below 0.3**: the pin was written against 0.2.x, and 0.3.0 has
  been timed only at kernel level, not in an end-to-end H3 run (#1997, #2003).

**Pricing and the server**

- Declared `per_step` pricing for H3 shots; it refuses unknown keys, and a
  `for_each` list prices frames per entry (#1931).
- `plan.host_memory.concurrent` on validate, and the UI's one-at-a-time line
  and host-RAM label in the event log (#1926, #1927).
- A bound `acknowledged_cost` keeps the server's `unpriced_reason` (#1929).
- `list_gallery` takes `offset`, so entries past `limit` can be paged (#1922).
- `set_request` can add a single item (`item`, `revision`, `why`) (#1977).
- The MCP Registry listing publishes. 0.24.0's first publish was refused
  because `server.json`'s description ran one character past the registry's 100.
  A test now checks the rendered `server.json` against the registry's own
  schema (#1955).

**Setup and plugins**

- `dw setup` registers Cursor, Gemini CLI and Codex CLI as well; `--clients`
  chooses, and `--status` reports them (#1985, #1986).
- A hand-edited JSON client entry is kept on uninstall: setup removes an entry
  only if it equals the whole entry it wrote (#1985). Codex's TOML block is
  checked for ownership, its backup keeps mode 0600, and uninstall resolves the
  real path (#1998).
- `dw-remote`, a skills-only plugin for a machine that reaches dw over HTTP
  (#1928). `plugin.update` names the reinstall pair for `dw` and `dw-remote`
  (#1940).

**Models and templates**

- `kandinsky6/upscale-clip`: a faithful 2x of the user's clip on VSR 2.0, and
  the plugin routes "upscale this clip 2x" to it (#1936, #1937, #1938).
- `ace-step/music`: ACE-Step 1.5 XL turbo (#1953).
- `flux3/typography`: Klein for legible text, tiled 2048² (#1960).
- `kandinsky6/generate-and-upscale`'s audio track is as long as the picture
  (#1962). The K6 upscale VRAM figures are the measured peak reserved
  (22.8 / 21.8 GiB), not 19.3 GiB (#1961).
- H3 cache guidance: MagCache at 0.06 with copyable ratios, `first_block` 0.08
  as the fallback (#1964).

**Audio tasks**

- `gain_audio` gains `regions` and `ramp_ms` (#1972, #1982); no ramp is added at
  a track's start or end.
- `loop_audio` gains `length_of`, which sizes a bed to another track's audio,
  and a `mute-region` template (#1973); and `rms_dbfs`, with
  `assemble-and-score` taking an external bed (#1974).
- `unscripted_speech` reports `at.regions`, which name `mute-region` (#1975).
- A generated room-tone bed recipe in the audio skill (#1976).
- `quiet_by_design` in the level rules: `shot_level_spread`, `seam_level_step`
  and `inner_level_step` honour it (#1978).
- `interpolate_frames`' shot record changes where the picture does (#1952).

**Warnings and fixes**

- `validate` warns that an untrusted Hub kernel fails at load without
  `DIFFUSERS_TRUST_REMOTE_KERNELS` (#1971).
- A chain resumed with an anchor warns that its unanchored kept segments stay
  unanchored (#1900).
- `validate` warns when a chain anchored on `segment_1` is given
  `anchor_strength: null` and `anchor_mode: null` without `anchor: none`: that
  pair runs the full match, not no anchor (#1901).
- The video-reference label in the plan prints the applied factor and names an
  empty clip list (#1958).
- The wait text points at Client time limits and drops "~60" and "loop"
  (#1956); `set_request`'s 200-character cap on `why` is stated (#1969).
- The H3, `long-form` and `series-episodes` skill references and the
  acceleration guide say a same-seed draft doesn't guarantee the final's
  composition, and add a whole-take check before a final is accepted: a cinema
  final with its draft's exact arguments cut to a reference portrait mid-shot.
  When the arguments match, re-roll the final's seed or drop a reference
  (#1911). A probe was declined: ~50-75 GPU-h to resolve a ~4% rate; it
  reopens on a second field report of a final cutting away when its same-seed
  draft was clean. A 2-reference re-run of the shot came out clean: one sample,
  not a rule.

### 0.24.0

<!-- Drafted from v0.23.1..develop at release prep (2026-12-11), with the release review's fixes (#1899) folded in. Paste into the GitHub release body once the tag has published: gh release edit v0.24.0 --notes-file ... -->

This release is about a narrated take that holds its look, and about a
server that says what it will download and survives the Hub being away.
The narrated take's default shot now runs a latent anchor that damps the
texture a long chain builds, and a walk longer than one chain gets a
measured hidden reset as a catalog shot (#1886, #1888). A Preferences tier
can fetch its model before its first job (#1826, #1827). A model in the
local cache loads while the Hub is unreachable, and a component that fails
to load says so at the load (#1877). A saved video can carry the recipe
that made it (#1880).

**Breaking and behaviour changes**

- `templates/minimax/narrated-take`'s `dialogue` shot (the default) now runs
  the latent anchor: `anchor: segment_1`, `anchor_mode: contrast` at
  `anchor_strength` 0.7. It damps the high-frequency growth a long chain
  builds, for 30 s or less between resets, and drains saturation a little.
  Turn it off with `shot: dialogue_unanchored` (the JSON equivalent is
  `anchor: none`, `anchor_strength: null` and `anchor_mode: null`, all
  three: nulling only the last two leaves the full match on, #1901); a take
  started before this change needs that shot to resume unanchored. `anchor_mode` is no
  longer marked experimental, and `minimax/repair-segment` gains
  `latent_anchor_mode` for repairing a contrast take (#1814, #1886).
- **A video file named for an image argument is refused at validate**
  (#1892), as is a video named for a task's still-picture argument:
  `analyze_face_drift`'s `reference`, `composite_masked`'s `generated` and
  `mask` (#1893). The run refused these already, after the model had
  loaded. When the value came through a declared variable the error names
  the variable and says what to pass to it (#1896).
- **Validate warns when an argument sets a variable nothing reads**
  (#1839). `templates/image-to-image` now passes its `width` and `height`
  to the step (defaults 1024, the pipeline's own), and
  `templates/community-pipeline` drops `num_images_per_prompt`, which its
  edit step could not honour.
- **`python -m dw.run name=null` sends a JSON null**, so the CLI can clear
  a variable (`stop_after=null`, `lora_model_name=null`). The exact word
  only; the literal string "null" goes over MCP or the API.
- **`templates/minimax/turn-away-reset` and the download routes refuse
  more:** the template declares its VRAM ceiling (about 19.7 GB at its
  defaults) and is refused on a smaller card, where it used to warn; and
  `POST /api/models/download` and `/prefetch` answer 409 while a dw or
  diffusers update is running.
- A component whose load fails on a modular pipeline fails the job while it
  loads, naming the component, where it loads from and the error diffusers
  swallowed (a bad `load_components.revision`, a missing file, the Hub
  unreachable). It used to stay unset until a later block died on
  `NoneType` - the class #1219 fixed for out-of-memory only (#1877, #1881).
- The inpaint templates' final output is now the composite; the raw
  inpaint moves to `intermediate` (see `composite_masked` below).

**The narrated take and the turn-away reset**

- `anchor_mode: contrast` is a second latent-anchor mode for an H3 chain:
  it only shrinks a channel's spread toward the anchor's and damps
  high-frequency growth, with no mean match, so it does not pull colour the
  way the full match does (#1823). `bench/records/narrated.md` has the
  measures and the saturation it costs.
- `templates/minimax/turn-away-reset` is the hidden reset between two
  anchored chains of a walk: the speaker turns away from the chain's last
  segment and the shot bridges back onto a landing still, with the
  turn-away's first 2.8 s muted and faded in and each half levelled apart.
  A `landing_identity` check scores the landing against the speaker
  reference (#1888). The `long-form` skill's *Narrated walk* row says when
  to use it: anchored chains of 30 s or less, the reset between them
  (#1889).
- The `long-form` skill no longer offers `shot: standing` past about 30 s;
  the 85 s figure stays as a measurement (#1897). The `minimax-h3` skill
  drops rerollable and in-shot-cut takes before choosing among held-frame
  takes, and checks a lone take for a cut by eye (#1852, #1854).
- `keystone_face`, a face-region keystone for the experimental hybrid
  windows, keeps only the rows under the first frame's face box (#1784,
  #1785). It is experimental and no template sets it; the 0.23.0 note
  described it ahead of its release.
- An H3 chain is not guaranteed to repeat bit for bit at one seed; the
  guide now says so (#1831).

**Downloads and the Hub**

- `POST /api/models/prefetch` starts downloading what a run of a workflow
  would fetch: the diffusers file selection the plan sized, a component's
  folder at its revision, or a single file. It answers with the downloads
  it started and each entry it skipped, with the reason (gated, not found,
  fetched on first run). Validate and prefetch share one admission path
  (#1826).
- A Preferences tier that downloads before its first job offers **Download
  now**, follows the downloads, and names a failed or cancelled one
  (#1827, #1832).
- A component-folder override is planned by its files at the pinned
  revision, so it leaves `downloads_required` once cached (#1835). A
  download counts files the cache already held, the Hub's shared blob store
  included, and fails naming any file not cached at its commit (#1837).
- A model fully in the Hugging Face cache loads while the Hub is unreachable.
  A component load that fails to reach the Hub, or gets a 502, 503 or 504
  from the gateway in front of it (not a 4xx or 500 it answered, not an
  out-of-memory) is retried once from the local cache, for the
  revision asked for, and the job warns `hub_unreachable_cached` with the
  cached commit it loaded. A sharded checkpoint used to fail outright, since
  diffusers asks the Hub for it unguarded. A model not fully cached fails
  with "the Hub was unreachable and ... is not fully in the local cache" and
  the network error (#1877, #1882).

**Media and tasks**

- `embed_metadata` on a `video/mp4` or `video/quicktime` result writes the
  generation record into the file as a `dw` container tag, with a readable
  `comment` line, in the same remux that makes the file faststart; the
  picture, sound and frame rate are unchanged. `get_gallery_metadata` and
  the REST gallery read it back, the run page loads a tagged clip's recipe,
  and its tile shows the seed line (#1880, #1883). It is off unless the
  result sets it.
- `composite_masked` puts an inpainter's output back into its source through
  the mask (feathered, `feather` default 8): outside the mask the result is
  the source's own bytes, at the source's size. `templates/inpaint`,
  `templates/segment-and-inpaint` and `models/z-image-inpaint` end with it;
  their raw inpaint moves to `intermediate` (#1856, #1859).
- `concat_videos` places an inner shot that carries no measured span by
  its frames, instead of leaving it off the join's shot record (#1865).

**Licences**

- The MiniMax licences' territory exclusion and revenue thresholds are
  stated in `docs/ATTRIBUTIONS.md`, the H3-Image catalog description, both
  READMEs and both skills (#1829).

**Fixes from the release review** (#1899)

- The Hub-outage retry recognises huggingface_hub 2.x's own transport
  errors. As first built it retried a standard `from_pretrained` only on a
  refused port or a failed DNS lookup; a connect timeout, an unreachable
  network, a reset or a read timeout now retries from the cache on both
  load paths. A retry that fails for another reason says what it failed
  with.
- Embedded metadata no longer carries a server path: an argument that
  resolved to a file under the workspace, the asset libraries, the output
  root or the home directory is recorded as its `asset:` or `output:`
  reference, else its file name. This held for images too; video tasks,
  whose arguments are mostly files, are where it showed. A path typed
  literally into the workflow is still embedded as written.
- A video record over 1 MiB is written without its workflow block, or not
  tagged, with a warning (the reader refused it silently); control
  characters no longer cut the `comment` short; brand tags are not doubled.
- A prefetch honours a pinned revision on a whole-repo entry instead of
  downloading `main`, plans an override repo's component as that
  component's folder instead of the whole repo, brings a modular repo's
  root index with its components, and treats another variant of a repo
  already downloading as its own download.
- The Preferences card no longer reads "downloading…" after its downloads
  finished: it re-checks, then says ready or shows what is still missing
  and offers Download now again. Its memory is per target, tier and
  arguments.
- The job page reads a clip's seed line without decoding its soundtrack
  (`GET` gallery metadata takes `probe=false`).
- An `anchor: none` chain with anchor keys left set is refused in one
  message naming every key. The narrated-take description and the guide
  cap `standing` at 4 segments as the skill does, and the skill gives
  `repair-segment`'s range as 2 to N.
- `concat_videos` with an `fps` override places unmeasured inner shots at
  the input's own rate. A null `metadata` hint over MCP no longer blames a
  missing `embed_metadata` for audio, webm or gif.
- `dw setup` counts any HTTP answer on the port as a server, so a
  `dw-serve --token` it cannot read is not taken for a free port; it asks
  before restarting a service whose job state it cannot read.
- Left as found: a pre-0.24 `dialogue` take resumed with defaults mixes
  unanchored and anchored segments with no warning (use
  `shot: dialogue_unanchored`) (#1900).

**Dependencies and deploy**

- No dependency floors changed. UI lockfile: cross-spawn 7.1.2, dompurify
  3.5.1, minimatch 11.0.10. The engine changes need a server restart (the
  persistent worker) after deploy.
- Not yet exercised at release: the `.mcpb` in Claude Desktop, the plugin's
  server in Cowork, and the Windows bootstrap on a real machine (#1923).

### 0.23.1

<!-- Drafted at release prep (2026-11-28). Paste into the GitHub release body once the tag has published: gh release edit v0.23.1 --notes-file ... -->

A packaging fix for 0.23.0. The engine, server and UI are unchanged.

- **The Docker image builds again.** 0.23.0 published no image:
  `scripts/build_dist.sh` listed the example catalog with git, which the
  image's build stage does not have. `dkackman/diffusers-workflow:0.23.1`
  and `latest` are the first images of the 0.23 line.
- The `.mcpb` packer's lockfile holds `tmp` at 0.2.7, past two path
  advisories in 0.0.33. `tmp` is a build-time dependency of the packer and
  is in nothing dw ships.

### 0.23.0

<!-- Drafted from v0.22.0..develop at release prep (2026-11-28), with the feat/installer branch notes folded in. Paste into the GitHub release body once the tag has published: gh release edit v0.23.0 --notes-file ... -->

This release makes dw something you install with one line and ask for a
picture without naming a model. A bootstrap script installs dw, starts it as
a service and registers it with Claude (docs/INSTALL.md). A server now keeps
a **preference** per kind of ask, a ladder of models by tier, so "draw a
lighthouse" runs on the best model this host can hold (#1721, #1762). The web
UI was rebuilt around a few shared pieces: one way to load and refresh a
page, one media viewer, described errors, and Undo in place of most confirm
dialogs. Estimates lean further on this box's own history.

**Breaking and behaviour changes**

- **`templates/ltx2/generative-upscale` refuses a `width` or `height` that
  is not a multiple of 64** (was 32), and `templates/ltx2/upscale-clip`
  rounds its render size up to one, with a default height of 576 (was 544).
  The 2x reference is encoded at half size and floored to a multiple of 32,
  which squashed the picture (#1809).
- **`templates/minimax/replace-performer` has an identity-neutral default
  prompt** (#1790), and warns `value_left_at_default` when a cut is left on
  it: the default names no pose, so the replaced performer may not fit the
  mask (#1810).
- **Only the user closes a request (#1716).** An agent proposes the close
  (`set_request(propose_close=...)`); a `state` of done or abandoned written
  by an agent is refused.
- **A LoRA whose keys match no module fails at load**, naming the file,
  instead of loading and doing nothing (#1590).
- **A composed child whose `variable:seed` is null runs under the parent's
  drawn seed** (#1641, #1725), and an image's metadata records the seed that
  rendered it, not the parent's (#1765).
- **A cancel that no step boundary honours terminates the worker (#1746).**
  The job ends cancelled; the models that worker held are loaded again by
  the next job.
- **More is refused at validate:** a composing step's arguments outside the
  child's variable constraints (#1756); a required variable left out when
  validating a stored workflow (#1758); an H3 `reference_type` that names no
  class (#1554); `previous_result:` as `export_timeline`'s stored file
  (#1613).
- **The dw and diffusers update controls are on Server → System**, not the
  Models page (#1799). The Status page is now Activity, Connect and System.
- **Workflow, prompt and note writes take preconditions.** `ETag` on reads,
  `If-Match` and `If-None-Match` on writes; an upload with
  `If-None-Match: *` is create-only. A write without a header behaves as
  before.

**One-line install** (docs/INSTALL.md)

- `curl -LsSf https://github.com/dkackman/diffusers-workflow/releases/latest/download/bootstrap.sh | bash`
  on macOS and Linux, and the `bootstrap.ps1` line on Windows, install uv, a
  Python 3.12 venv, the right torch build, dw from PyPI and diffusers `main`
  (from a GitHub archive, so no git), then run `dw setup`. Re-running the line
  upgrades dw and keeps the torch build chosen the first time. The scripts and
  their `SHA256SUMS` are attached to every release.
- `dw setup` starts `dw-serve` at login as a per-user service (launchd,
  systemd with an offer to enable lingering, or Task Scheduler), registers dw
  with Claude Desktop, and installs the `dw` plugin and the `dw-notes` channel
  in Claude Code. It merges every config change, backs the file up first and
  removes only what its manifest records. `--status --json` is a contract a
  wrapper can poll; `--uninstall` undoes it.
- `dw agent` starts Claude Code with the notes channel loaded.
- **The plugin carries the `dw` tool server.** One plugin install gives Claude
  Code and Cowork both the skills and the tools. A machine with the plugin that
  never ran `dw setup` (a checkout, or a laptop using a remote GPU box) sees
  that server fail to start: run `venv/bin/dw setup --no-service --no-desktop`
  from a checkout, or keep a hand-added `dw` registration, which setup reports
  as a duplicate.
- **Update dw** on the Server → System page upgrades an installed copy and restarts it;
  any other server shows the one-liner instead.
- Each release carries `dw-mcp-<version>.mcpb` for Claude Desktop, and lists it
  in the MCP Registry as `io.github.dkackman/dw` once `MCP_REGISTRY_PUBLISH` is
  set (after the Desktop check).

- The wheel carries the example catalog, and `dw-serve` offers it on a
  first start. A release's `bootstrap.sh` and `bootstrap.ps1` install that
  release's version (#1772).
- The System page and `GET /api/server` say when a newer dw is published
  (#1770). While an update is being applied the server refuses new jobs
  until it restarts.
- Not yet exercised at release: the `.mcpb` in Claude Desktop, the plugin's
  server in Cowork, and the Windows bootstrap on a real machine.

**Model preferences** (#1721, #1723, #1724, #1762; WORKFLOW_GUIDE.md *Model preferences*)

- `preference:text_to_image` in a workflow resolves, at plan time, to the
  first workflow on the asked tier's list that fits this host: its device,
  the card's VRAM as dispatch reads it, and host RAM as admission reads it.
  The plan names the pick and every target it passed over, with the reason.
  A job is pinned to what its plan resolved, and a rerun replays it.
- Three tiers ship for `text_to_image`: `draft` (SD 1.5), `standard`
  (Z-Image Turbo, then its SDNQ build) and `best` (MiniMax-H3-Image on CUDA,
  then Qwen-Image-2.1). A key's contract names the arguments every target
  takes; one a target declines is dropped with its stated reason.
- `templates/preferred/text-to-image` composes the preference:
  `python -m dw.run workflows/templates/preferred/text-to-image.json
  prompt="a cat" tier=best`. The plugin's new `choosing-a-model` skill
  routes an ask that names no model, family or workflow to it and reads the
  plan's preference line before spending.
- A server keeps its own ladders over the shipped ones: REST
  `GET`/`PUT`/`DELETE /api/preferences[/{key}]` with an `etag`, a dry-run
  check of an unsaved ladder, and MCP `get_preferences`. Server →
  Preferences in the UI shows what runs here per tier and why, edits a
  ladder by drag with a live check, sets the default tier, and resets a key
  to what ships.
- MiniMax portraits and storyboard boards draw through a `portrait_workflow`
  variable, a cost driver, so another image model can be named and is priced
  as itself (#1722). Composing templates hand their child's knobs down as
  variables (#1725).

**Cost and estimates**

- A run at steps, a canvas or a tier this box has never run scales its own
  default-shape history by the drivers that moved, instead of falling to the
  curated row (#1795). Same-bucket history at another frame count is
  rescaled by frames, not discarded (#1696).
- A `cost` row may declare `first_at_shape`, the extra minutes of a first
  pass at a shape this box's compile caches have not seen (#1763, #1764).
  A task-only workflow is priced from declared task rates (#1698).
- A repo's download is sized by the files `from_pretrained` would fetch, not
  the whole repo (#1580, #1745); a component set to null, a
  `model_index.json` setting, and a component an older snapshot already
  holds are not counted as downloads (#1588, #1741, #1759).
- `list_workflows` reports the same observed history as `get_workflow` and
  the plan (#1789). A composed child the parent's cost row already holds is
  not added twice (#1773).
- VRAM: every H3 Ref2VA template charges a video reference by its size
  (#1798), and the LTX-2.5 and Ref2VA bases were recalibrated so shapes that
  run on a 24 GB card are admitted (#1586, #1796, #1802).
- A quantized-cache hit is read ahead into the page cache beside the load:
  a first denoise pass on a cold cache fell from 95 s to 17 s on
  MiniMax-H3-Image (#1807).

**Requests**

- An item reads `revised` when its plan, or the text of a prompt it names,
  changed after a take was accepted; each take records its prompt digests
  (#1557, #1558).
- The agent names the note ids it answers in `set_request`'s `why` (#1538).
  A failed take says why on the request page, a list row says what needs
  you, and a close the agent proposed shows on the row (#1717).
- A reused request id starts with no attempts (#1761), and un-accepting a
  take makes its item read revised again.

**Tasks and measures**

- `analyze_held_frames` and the `held_frames` rule in `assess_output` find
  runs of repeated frames in a take (#1552), and `interpolate_frames` with
  `refill: "held"` re-times them between their anchors (#1553).
- `fit_to_model` letterboxes onto a model's grid with a `black`, `edge` or
  `blur` fill and records the fit; `paste_into_box` puts the result back
  (#1541, #1567).
- `shot_bed_drop` flags a shot whose noise floor falls far below its
  neighbours' bed (#1718). `slice_audio` takes `past_end: "excerpt"`, and
  `assemble-and-score` gained `bed_*` variables for laying a bed under a cut
  (#1719).
- A task refusal names its step and variable (#1719). `judge` asks again
  for a number, then scores low with a warning, instead of failing the run
  (#1755).
- A device correction, the 8 fps fallback and automatic attention slicing
  are job warnings (#1727). The run manifest records torch numerics and the
  enhancer model that ran (#1728).

**H3 and the catalog**

- `templates/qwen/transparent` writes a transparent (RGBA) PNG from
  Qwen-Image-2.1 (#1709), and the gallery reports alpha coverage (#1735).
- `experimental_hybrid_windows` generates a long take in blended windows
  with held audio, an ordered phase and a keystone anchor, whole-frame or
  face-only (#1569, #1570, #1572, #1784). It is experimental and no template
  sets it: on the 60 s walking take the keystone holds the face, but the
  background resets at every window start (#1188's close-out). The bench
  record is `bench/records/hybrid-windows.md`.
- MiniMax-H3-Image is measured on MPS (#1730), with MPS cost rows for
  Z-Image, its SDNQ build and Qwen-Image-2.1 (#1712) and measured CUDA rows
  for Z-Image SDNQ, FLUX 3 Klein and Krea 2 (#1711). A pre-quantized SDNQ
  load on MPS turns off saved quantized matmul (#1744).
- The H3 video VAE leaves the accelerator after an encode or decode (#1737).
  `clear_memory` also releases tensors transformers and diffusers memoize,
  which had left about 72 MB on each card (#1800).
- `qr-code` runs on the SD 1.5 base with the QR ControlNet (#1757).

**The plugin**

- New skill: `choosing-a-model`. `get_server_info` carries a `plugin` block,
  and each skill states the release it was written for, so a session can
  say when the plugin is out of date (#1560).
- `minimax-h3` and `ltx-2.5` gain an intents index (#1555, #1556). From
  bench records: a place card holds a set across shots (#1582), a costume
  change is one portrait with the clothes named per shot (#1594), and
  `cinematography` gains a continuity note (#1705). The cut-and-score pass
  finishes in one job and can place the score on a beat (#1700).
- A new `agent-rules` guide gives a client without the plugin the rules the
  skills carry (#1547).

**Web UI**

- Every page loads through one `resource` with a declared freshness: a
  write made elsewhere (an agent, another tab) shows on the open page, a
  quiet reload keeps edits, focus and selection, and an open document says
  when it changed underneath. The server keeps change counters per workspace
  for it (`GET /api/workspaces/{name}/changes`, #1563).
- One media viewer, fitted to the window, with zoom, frame steps, swipe and
  full screen. Every file is the same tile, and a panel shows what made it,
  open and copyable.
- Errors are described copy with the detail to unfold; no raw engine text
  reaches the screen. A failed job leads with the step, the reason and the
  remedy.
- Star, remove a step or variable, mark done and abandon act at once with
  Undo; destructive deletes still ask.
- The gallery searches prompts and notes, sorts, groups by date and
  collapses folders. Filters live in the URL on every list, and Back
  restores where you were.
- The run page puts essentials first and folds the rest, keeps what you
  typed, and gives one verdict and one plan in plain words. The workflow
  editor validates live and sends each error to its step or variable.
- The Requests list says everything that needs you, held items first, and
  the run dialog can retry failed items.
- Keyboard and screen reader: a skip link, named dialogs, `/` searches and
  `?` lists the shortcuts. The server gzips the UI and caches its hashed
  files, and a loading shell paints before the bundle arrives.

**Fixes**

- `host_memory_job_peak_rss_mb` no longer under-reports a job run in a worker
  that peaked earlier: when a job raises the process's peak, it is the new peak
  minus the worker's resident size when the job started, not the growth above
  the earlier mark (#1754).
- A run that wrote only non-media files no longer demotes what it read
  (#1614); a JSON-only job has a proof output (#1740); a lone still is
  written as a one-frame video (#1751).
- Saving or patching a workflow validates against the workspace's own asset
  library and outputs (#1739). A run's catalog entry is named correctly
  under a root reached through a link (#1686).
- A join that saves no file still warns of its shot-name collision (#1794),
  and `analyze_shots` no longer lists `shot_bed_drop` as applied on a file
  with no shot boundaries (#1792).
- A changed chain `check` or `retries` is read from the chain block, not by
  variable name (#1795).

### 0.22.0

<!-- Branch notes (feat/review-gate, with fix/notes-1529-1530 merged). Fold into the release-prep draft for 0.22.0 and paste into the GitHub release body once the tag has published: gh release edit v0.22.0 --notes-file ... -->

**The review hold** (#1521)

- An agent that has planned and priced a request can hold its items for you
  to look at before they run. Each held item carries a deadline,
  `review_until`; the request page shows how many items are held, counts
  down to the deadline and says whether an agent session is listening. A
  note you leave on the request or the item redirects the hold: the agent
  revises instead of running. **Run now** opens the same priced dialog as
  any other run, so a held item is never started for you.
- A hold defers a run you already approved in chat; it does not replace
  that approval. When the deadline passes with no note, the agent runs
  exactly what it quoted, and a changed plan or a quote well off the one
  you were given means no run and no new hold: the agent clears the hold and
  gives the new figure, and you run it from the priced dialog or say yes. Nothing on the server starts
  a job at the deadline: the notes channel tells the open session with a new
  `review_due` event (`stale` when the hold was set before the session
  connected). With no session listening, which needs Claude Code started
  with the development-channels flag, nothing runs and the items wait for you.
- The `script-to-video` skill's request reference says when to hold and how
  the agent answers each event.
- REST: a request item takes `review_until` (an ISO time with an offset,
  60 seconds to 24 hours ahead) and reads back `review_set_at` and a derived
  `review` (`{until, state, seconds_left}`). The same fields are on the MCP
  `set_request` and `get_request` items.

**Notes reach the session whichever workspace it is in** (#1529, #1530)

- The notes channel (`dw-mcp --notes-channel`) now watches every workspace
  on the server unless `--workspace` pins it. Before, it watched only the
  default workspace (or `DW_MCP_WORKSPACE`), so a session that worked in
  another workspace never heard its notes and the request page said no
  session was listening. Each event names its workspace. Against a server
  older than this release the channel falls back to the default workspace.
- The note box puts your words first. Under the text, an **About** line
  holds the items, takes and files the note is about, with a small "+ Add
  an item" control that lists items by key; before, the item picker sat
  above the text box and read as a list of suggested notes. A note goes
  out only with words, and a closed box shows nothing pending, so nothing
  looks sent that was not.
- REST: `GET /api/requests` lists every workspace's open requests in one
  read (each row a request summary with its `workspace`; `unreadable` names
  a workspace whose ledger cannot be read). Marked `X-DW-Notes-Channel: 1`,
  it counts as a channel poll of every workspace for
  `GET /api/workspaces/{name}/notes-channel`.

**The request page, from a first real run** (#1532)

- The header gives the agent's latest word under what needs you, so an
  answer like "ready for take 2, not run" or "awaiting go-ahead" is on the
  page, not only in Plan changes. A note's own status line now says when
  the agent answered rather than quoting it.
- A done item has **Another take…** on its row. Open, an item shows its
  takes once, its buttons lined up, and keeps its jobs and outputs links in
  its menu. A take and its file are one reference chip on a note.
- The request skill: after a note at the same price the agent holds the
  revised items again with a fresh countdown, and a note that changes
  something the whole set shares is carried over to the other items.

**Fixes**

- The worker's trust check no longer decodes each input clip and fetches
  each URL input a second time on every job; with `--trust-workflows` it
  does no work at all (#1510).
- A workflow naming a refused `pre_load_modules` entry is refused at
  validate and at submit, with no job, instead of being queued and evicting
  the models warm on the card before the loader refused it (#1511).
- An H3 `references` entry that names no loadable reference class (a `type`
  key instead of `reference_type`, or a bare class name) is now a validate
  error at its path, instead of passing and being skipped by every
  reference check (#1512).

### 0.21.0

<!-- Drafted from v0.20.0..develop at release prep (2026-11-20). Paste into the GitHub release body once the tag has published: gh release edit v0.21.0 --notes-file ... -->

This release gives an ask a record and the web UI most of what an agent
could already see. A workspace now keeps a ledger of requests: what was
asked, the plan of items, and the jobs made for each (#1458). A performer
can be replaced across a cut take (#1194). Two model families arrive, Pika
H3 Flex (#1316) and MiniMax-H3-Image (#1317). The UI validates a run as you
edit it, shows a chain's segments with repair and continue, reruns a job
with changes, and shows findings, the event log, step timing and the
server's runtime (#1445-#1456).

The Requests page is where a piece is now directed. It says where each ask
stands and what needs you, and from it you accept a take, drop or reorder
items, and run what is ready at a quoted price. A note left on an item is
the instruction: with the new **notes channel** (`dw-mcp --notes-channel`,
on Claude Code's channels research preview) an open session is told the
moment you save one - "off lipsync, reroll this and recut" - and the plan
change it writes back is the answer.

**Breaking and behaviour changes**

- **diffusers floor raised to 0.43.0 (#1315).** `pyproject.toml` now
  requires `diffusers>=0.43.0` (was `>=0.42.0`), the release develop's code
  needs. The Models page / REST "revert to a known-good release" now
  installs 0.43.0. The LTX-2 `two-stage` and `refine-clip` templates name the
  latent upsampler at `diffusers.models.latent_upscaler`, its 0.43 home; the
  old `diffusers.pipelines.ltx2.latent_upsampler` path still loads until
  diffusers 1.0.
- **transformers floor raised to 5.21** (was 5.19.0), the first release with
  SAM 3's video classes, which `track_people(backend="sam3")` needs (#1405).
- **macOS: torch pinned below 2.15 (#1395).** torch 2.15 with the
  fp4-fp8-for-torch-mps autoload fails `scalar ** mps_tensor`, which breaks
  every Grounding-DINO run (`segment`, `track_people`,
  `replace-performer-cuts`). The pin is lifted when fp4-fp8-for-torch-mps or
  torch fixes the `_to_copy`/`copy_` override interaction.
- **A plain rerun repeats the original's drawn seed (#1492).** `rerun_job` /
  **Run again** on a workflow whose seed is null now reproduces the job;
  pass `new_seed=true` / **New seed** for a different take. In 0.20.0 a
  plain rerun drew a new seed.
- **A boolean is refused for a float variable (#1354).**
- **`experimental_refine_windows` is now `refine_windows` (#1376)**, on by
  argument with no environment flag. The old name is refused, and the
  refusal names the new one.
- **More is refused at validate rather than after the load:** an H3
  `num_frames`, `width` or `height` the pipeline would refuse (#1364); an H3
  refine whose `trim_video` source is off the 17n+5 grid (#1372); an H3
  video reference shorter than the conditioner's minimum (#1422); a Pika
  audio reference outside 2 to 15 s (#1427); an empty list for a variable
  with a `min_length`, such as `images: []` (#1424).
- **A mag cache on a fixed step-list sampler warns at validate and is
  dropped at load (#1430).**
- **A scheduler's `from_config_args` string options are literals, not type
  references (#1491).**
- **Host-RAM admission.** A workflow with no run of its own and no
  declaration inherits its catalog template's host-RAM peak
  (`plan.host_memory.basis: "inherited"`, #1436), and a warm idle worker on
  another card is released when the gate needs its memory (#1407).
- **`narration-long` and `narration-retime` are catalog shape `audio`
  (#1338).**
- **A checked chain quotes at least the unchecked chain's worst case
  (#1334).**

**The notes channel** (new; Claude Code research preview)

- `dw-mcp --notes-channel` is a tool-less stdio process that watches a
  workspace's open requests on a dw server and tells an open interactive
  Claude Code session when the user saves a note for the agent, quoting it
  and naming its request and item. When the session connects it lists the
  notes already waiting, once, and asks before spending on those.
- The agent reads the plan with `get_request`, acts through the normal
  tools under the cost gate, and says what it did in the `why` of its next
  `set_request`; the page's note line then reads "The agent has updated the
  plan since". Nothing is typed back: the plan change is the reply.
- Setup is an `.mcp.json` entry named `dw-notes` and a session started with
  `claude --dangerously-load-development-channels server:dw-notes`
  ([MCP.md](MCP.md#the-notes-channel)). It works in an interactive session
  only, not `claude -p`; without one, a note is still read on the agent's
  next write, as the page says.
- A note can reference what it is about: an item, a take (a job) and one of
  its files, several at once on the request's own note. You write notes from
  the request page, a job page or the gallery, an item holds a list of them,
  and the event and `get_request` name each reference. The save button reads
  "Send to agent" when the server has seen a channel poll in the last 30
  seconds and "Save note" when not; "listening" cannot know a session
  started without the development-channels flag drops the events.
- REST: `POST`/`PUT`/`DELETE /api/workspaces/{name}/request-notes` writes
  one note (the user's only; no MCP tool calls it),
  `GET /api/workspaces/{name}/notes-channel` says whether a channel is
  polling, and a gallery file's metadata lists the request-linked jobs that
  made it (`linked_jobs`).
- It relays text written by whoever holds the dw server's token, into a
  session that can spend GPU time: point it only at a server you control.
- The channels contract is Anthropic's research preview and may change.
  Not yet exercised against a live Claude Code session at release.

**Requests** (#1458)

- A workspace ledger of what was asked: a request holds a goal and a plan
  of items, and each item links the jobs made for it. MCP `get_request`,
  `set_request` and `delete_request`; `run_workflow(request="<id>/<item>")`
  links a job; REST `GET`/`PUT`/`DELETE
  /api/workspaces/{name}/requests[/{id}]`; `?request=` and `&item=` filter
  the jobs and gallery lists, and `list_jobs` and `list_gallery` take the
  same filter as `request="<id>"` or `"<id>/<item>"`.
- A read shows its proof: each attempt and each item's result names the one
  output that stands for the job (`output: {name, kind}`), an item says
  whether it is `ready` to run, and a list row carries `ready` and a
  `cover` of up to three latest results - no job read per attempt.
- The user closes and reopens a request and leaves notes on the whole of it as
  well as on an item; the agent reads them before its next write and never
  changes them. The item's `accepted` names the keeper.
- A ledger does not fill for good: only open requests (100) and live items
  (200) count against the working caps, a request can be deleted, and
  dropped items can be purged. Two servers on one workspace cannot lose
  each other's write, and a `requests.json` that is not a ledger is
  reported and never replaced.
- A workspace cannot be named `requests.json` or `workspace.json`, and a
  reserved name is refused in any letter case.
- Requests pages in the UI: where each request stands and what needs you,
  each item's result, takes and minutes spent, and a note for the agent
  that it reads on its next write.
- The request page edits the plan: accept a take as an item's result, drop
  and restore items, reorder them by drag or keyboard, with undo. An edit
  made while the agent rewrites the plan is applied on top when its item is
  unchanged, asked about when it changed, and never sent as a stale plan.
- The request page runs items: what is ready, one item, or another take of
  a done one, each priced first in a dialog that says what will not run and
  what becomes ready next; every job is linked to its item and bound to the
  quoted plan. A request is marked done, abandoned, reopened or deleted
  from its header.
- The `script-to-video`, `storyboard`, `series-episodes` and `long-form`
  skills open a request for an ask of three or more jobs.

**Performer replacement** (#1194)

- `templates/minimax/replace-performer-cuts` prepares a take: `detect_cuts`
  lists its shots on H3's grid and `track_people` writes one mask video per
  person. `templates/minimax/replace-performer` re-renders the masked
  performer cut by cut from references and puts each cut back over the
  take's own frames (`replace_cuts`), so the result is the whole take under
  its own sound. Pass only the cuts to re-render, in the take's order: a
  cut left out stays as the take has it, unrendered and unpriced.
- `track_people` takes `backend: "sam3"` (opt-in; gated weights under the
  SAM License). `trim_video` takes `pad_to`. `replace_cuts` is new.

**New model families**

- **Pika H3 Flex (#1316).** `templates/pika-h3/` text-to-video,
  first-and-last-frame and reference-to-video: six fixed passes over
  MiniMax-H3's weights, single clips only.
- **MiniMax-H3-Image (#1317).** `templates/minimax-h3-image/` text-to-image
  and multi-reference, a `models/` entry and the `minimax-h3-image` skill.
  CUDA only, with about 70 GB of host RAM.

**H3**

- `templates/minimax/h3-seam-pass` and `refine_windows` refine a long take
  in time windows (#1376, #1378), and a refine skips the decodes its output
  does not ask for (#1377).
- One whole-render guide on ref2va (#1413). `turbo_lead_in` (#1352) and
  keystone attention (#1393, behind `DW_EXPERIMENTAL_REFINE_WINDOWS`) are
  in the engine with no clear win measured; no template uses either.
- **H3 camera moves, measured on two seeds (#1379).** All 13 move ids in the
  `cinematography` vocabulary now carry an H3 verdict on seeds 42 and 7 in
  `compile-h3.md`, where seven read "not measured" before. The axial and
  vertical moves, push-in, crash-zoom and orbit landed on every clip. Both
  trucks and the whip-pan are partial: the whip-pan lands its reveal as an
  arc, not a pan. `tracking` and `handheld` vary by seed, and `handheld`
  never showed its shake. The record is
  `docs/proposals/audits/2026-11-move-seeds.md`.
- **LTX-2.5 camera moves, measured on two seeds (#1380).** All 13 move ids
  now carry an LTX-2.5 verdict on seeds 42 and 7 in `compile-ltx-2.5.md`,
  and the `cinematography` skill's own table covers 13 moves for H3 and
  LTX-2.5 (Kandinsky 6 keeps its six). Dollies, the left truck, crane-up,
  orbit and push-in landed on every clip. Whip-pan and crash-zoom are
  partial: a smooth reveal and a steady push, not a whip or a crash.
  `truck-right`, `crane-down` and `tracking` vary by seed. `handheld` was
  ignored on both seeds and on a reworded rerun, so its row reads "hint
  only, rarely honoured". Same record.

**Jobs**

- **Job list rows say why a job ended (#1449).** `GET /api/jobs` and MCP
  `list_jobs` rows of failed and cancelled jobs carry `reason`, the first
  line of the error (clipped to 160 characters), so a list can be triaged
  without a `get_job` per row. A restart tombstone also carries
  `restart_batch`, the key its batch groups by, for
  `rerun_job(restart_batch=true)`. Both are optional and additive.
- **The jobs page shows the reason, and offers a restart's jobs back
  (#1449).** Each failed or cancelled row shows its reason under the
  workflow name. Jobs a server restart cancelled raise a banner per restart,
  "N jobs were cancelled by a server restart", whose **Rerun…** previews what
  would be queued, with each estimate and a total, and queues only on
  confirm.
- `rerun_job(restart_batch=true)` and its REST form queue a restart's jobs
  again (#1370, #1371). A queued job says what it is waiting for
  (`queue_wait: gpu_busy`, `waiting_for`, #1355). `list_jobs` `total` is
  exact (#1466).

**Measures**

- `crop_face_track` `select` (#1348); `scored_from` on `analyze_face_drift`
  (#1421); `high_share` and `noise_floor_dbfs` per shot (#1464);
  `segment_looks` on `analyze_seams` (#1349); chain shot records carry
  their measures (#1474); `boundary_slack_seconds` (#1336).
- `match_levels` warns when a clip-held shot leaves the others above it
  (#1368), in the measure's own unit and naming `match_levels_lufs` for a
  LUFS match.

**Web UI** (#1445-#1456)

- The run page validates as you edit and shows the plan (#1446); a
  variable's declared rules sit under its field, and presets are a dropdown
  (#1447).
- Run again with changes (#1448); a chain's segment table with repair and
  continue (#1451).
- Findings and Assess in the gallery, and a job's event log (#1452); a
  per-step timing bar and peak host RAM (#1453); curated cost states its
  basis (#1454).
- A Runtime panel on the server page (#1455); catalog LoRA suggestions
  (#1456); a model's last job use (#1445); queue holds, phase stalls and
  live warnings (#1450).

**Security**

- A modular pipeline's `load_components` block is gated as
  `from_pretrained_arguments` is: `trust_remote_code` and `custom_pipeline`
  are refused there for an untrusted workflow, at validate and at run.
- `cache_dir`, `local_dir`, `proxies` and `mirror` are refused in both
  blocks for an untrusted workflow.
- A `loras` entry may set only `model_name`, `adapter_name`, `scale`,
  `alpha`, `weight_name`, `subfolder` and `revision` when untrusted; its
  weight file is `.safetensors` in every shape and the load is safetensors
  only, so a repo holding just a `.bin` no longer loads
  (GHSA-jmhv-58g4-fw8c).
- A second model a step names (`track_people`'s `sam_model_name` and
  `sam3_model_name`, a `load_components` repo override) is checked as
  `model_name` is.
- A job recorded before 0.20.0 no longer serves a shot's `file` by the
  server's absolute path from history (GHSA-5m72-m9g5-q8vp,
  GHSA-g84m-9567-rvmm), and an unreadable `requests.json` is reported
  without its folder.

### 0.20.0

<!-- Drafted from v0.19.0..develop at release prep (2026-11-08, extended 2026-11-13). Paste into the GitHub release body once the tag has published: gh release edit v0.20.0 --notes-file ... -->

This release is long-form media: one playbook for a piece longer than one
clip, with every lever measured on a bench before it became a default
(#1199). An H3 chain now carries motion and voice across its seams by
default, picks its drift counters from the kind of shot, can be asked for
by length, checks each segment and re-rolls a bad one, and can have one
segment repaired in place afterwards. Long narration and long music join
from takes and sections, a finished picture can be given its sound, and a
joined piece exports as an editor's timeline. A draft can be promoted, a
chain that died can be resumed, a join can be levelled in LUFS, a
narration can be checked against its script, and the job page draws the
timeline. A chain can check that each segment spoke its line, and a take of
one speaker can be held to a narration made first.

**Breaking changes**

- `templates/minimax/chained-segments` defaults to `continuity: guide`
  (was `last_frame`): each segment's last 22 frames and their audio are laid
  into the next as an H3 guide and trimmed off again. Every guide-vs-
  last_frame read on the bench was mixed or favoured guide, and the
  last_frame counters froze or held back a moving camera. Pass
  `continuity: last_frame` for the old behaviour.
- `templates/ltx2/chained-segments` sets `look_hold: true` by default. Seam
  look improved on both seeds and an LTX orbit was not held back. Pass
  `look_hold: false` to turn it off.
- `templates/minimax/chained-segments` sets `save_segments: true`: each
  finished segment is written beside the take while the chain runs and
  removed at the end unless `keep_segments`, so a chain that dies leaves
  something `resume_from` can continue. The final output is unchanged.
- `clear_memory` keeps the worker process alive; its result and
  `get_health` say so (#1240).

**The long-form playbook** (#1199, #1213)

- A `long-form` skill in the `dw` plugin: it splits a piece into scenes,
  picks per scene a single clip, cuts or a chain, sets the chain's shot
  preset and per-segment check, repairs one bad segment in place, joins long
  narration and music, and exports the cut. Every rule cites the bench
  record it came from (`bench/records/`). Static takes past about 30 s are
  cut into shots unless `shot: static_long`; any take drifts past about 35 s.
- The family skills point at it, and `cinematography` classes each camera
  move `static` or `moving` (#1200, #1255), so the playbook picks the shot
  preset from the move.

**H3 chains** (#1202, #1203, #1204, #1205, #1206, #1207)

- `shot` presets on `minimax/chained-segments`: `moving` (default) and
  `dialogue` are guide with no counters; `static` adds `anchor: segment_1`
  at 0.25; `static_long` adds `keystone: segment_1` at `keystone_slot:
  last`, which held a backdrop and a face for two minutes on two seeds where
  `static` crusts from about 42 s. A `presets` block is how a template
  declares one; any variable the caller passes still wins.
- `chain.duration_seconds` asks for a chain by its length. The plan derives
  the segment count, snaps the last segment to the pipeline's frame grid,
  and trims the stitched video and audio to exactly that length. A chain
  with no `frame_snap` derives it from the `num_frames` variable's
  constraint; one that cannot gets a validate warning.
- `chain.check` tests each segment after the first against the previous
  seam (jump, look, in-segment cut ratio) and segment 1's texture before
  keeping it; `chain.retries` (0-3) re-renders a failed one with an offset
  seed. On exhaustion the chain keeps the closest attempt and warns
  `chain_check_failed` naming the measure. The estimate quotes the worst
  case, 1 + (segments - 1)(1 + retries) renders (#1252).
- `chain.keep_segments` saves each segment as a playable mp4 beside the
  take and names it on the take's shots. `templates/minimax/repair-segment`
  re-renders one segment with a head guide from its predecessor and a tail
  guide from its successor and splices it into the take; only the repaired
  shots and those after it change (`chain_repair_cut`, `chain_repair_splice`).
- Counter keys, all measured and off unless a preset sets them:
  `anchor_strength` and `latent_anchor_strength` (#1190), `keystone` and
  `keystone_slot` (#1187), `guide_backoff` (#1189), `carry_pick: {sharpest:
  N}` (#1032), and `look_hold` (pickup, creep, texture, precompensate). The
  seam log line carries look_hold's measured and applied gains (#1251).
- `chain.resume_from` names one segment file of an earlier run of the same
  chain; the run reuses that run's finished segments (copied into the new
  take, named on its shots) and renders only the rest, under `last_frame`
  or `guide` continuity. A resume never changes the plan: a kept segment of
  another length is refused, as is a set that mixes silent and voiced
  files. The estimate prices only the segments left to render. A chain
  that fails after a segment was saved warns with the `output:` reference
  `resume_from` would continue from.
- `chain.stop_after: N` renders a probe: the plan stays the full take's and
  only its first N segments render. A second run with `stop_after` cleared
  and `resume_from` naming the probe's last segment continues it. The
  estimate prices the segments a probe or a resume renders.
- `resume_from` follow-ups: a fan-out resumes per iteration and a finished
  iteration renders in full; the variable that carries the reference may
  have any name; a kept file the load refuses leaves the copy; the resume
  hint names accepted files only (#1268, #1269, #1270, #1304, #1307).
- The spikes that lost on the bench ship dark behind experimental flags:
  latent carry between segments (plain, and `"levelled"`, #1322), the latent
  keystone, `anchor_every`, the late capstone, SelfLift, TST and the
  windowed refine seam pass (#1217).

**The words check** (#1262, #1297, #1298, #1299, #1300, #1308)

- `chain.check` takes `words_similarity_min` (null, off, by default): Whisper
  transcribes each segment's kept audio and compares it with the line the
  segment was to speak - `chain.lines`, one per segment, else the `<d>`
  dialogue of its prompt. A segment under the floor is re-rolled like any
  other failed check, and the warning names what was heard. Number words
  and digits compare equal.
- A line that opens inside the trimmed head is reported as
  `line_clipped_at_head`; a segment that passes with its opening words
  missing re-rolls, then reports. A carried dialogue line is cued past the
  guide span.
- `chain.prompts` and `chain.lines` may each be one `previous_result:` list.
  The estimate adds the transcription's cost when the check is on.

**The narrated take** (#1308, `docs/proposals/complete/narrated-long-take-complete.md`)

- `templates/narration-retime` (the `retime_narration` task) sets every
  pause of a spoken narration by the punctuation it follows and brings a
  word junction onto each segment boundary of the chain that will carry it,
  then checks the result against the script. It saves the retimed track and
  a report of words, pauses and boundaries. A pause is at most 60 seconds.
- `templates/minimax/narrated-take` is an H3 guide chain matched to that
  narration and holding it as the soundtrack: the speech heard is the
  narration itself, the guide carries picture only, and `narration_lines`
  cuts the script into one line per segment and fills `prompt_template` with
  it. It is run as a probe (`stop_after`) and then continued.
- What it holds, measured at about 86 s (`bench/records/narrated.md`):
  `shot: dialogue` to about 30 s; `standing` (keystone, no keyframes) to
  about 85 s on one seed, and she stands; `walk_keyframed` holds the face to
  85 s on two seeds and moves the camera (she stands; no walk), at the price of a hand-built
  keyframe per segment (`keyframes`, the chain's `keystone_images`). No
  preset cleared face, lip sync and motion together, and nothing is measured
  past 86 s. A longer piece is split into passages joined as cuts.
- Each shot's `check` records `face_drop`, the fall in face similarity to
  segment 1; `face_drop_max` fails a segment on it. `measure_lip_sync`
  measures a finished take. `templates/minimax/repair-segment` repairs a
  narrated take, its last segment included, at the take's own tier.
- The `long-form` skill routes a speaking subject in one place to it.

**Sound for a finished picture, long narration, long music** (#1208, #1209, #1210)

- `templates/minimax/add-sound` is an H3 audio pass: every video row holds
  the source clip's clean latent and only the audio is generated. The
  source keeps its own frame rate. At `listen_scale` 1 the picture is 42 dB
  PSNR from the source and every line is spoken.
- `split_takes` cuts narration text at sentence boundaries into takes of a
  measured word-complete length (37 s at 3 words a second); `narration-long`
  takes text in and speaks it in one call; `narration-from-takes` speaks a
  given list. `templates/check-narration` (the `check_narration` task)
  transcribes a finished narration and reports, per take, the words the
  speech dropped or added against the script, with a
  `narration_take_mismatch` warning naming each take to re-speak.
- `templates/minimax/music-long` renders sections of `{name, caption,
  lyrics, seconds}`, trims each to its length with an 8 s end snap to a quiet
  point, and crossfades them. `slice_audio` gained `past_end: "stop"` and
  `end_snap_seconds`.
- `concat_videos` and the other joins take `match_levels: "lufs"`: each shot
  gained to one integrated loudness (`match_levels_lufs`, default -16 LUFS)
  and held at -1 dBTP. `match_levels: rms` now holds at -3 dBFS so the AAC
  mux has headroom (#1248). `relevel-clip` exposes `limit` (#1261).

**Export and the job page** (#1211, #1254)

- `export_timeline` writes a joined piece as an OpenTimelineIO `.otioz`
  bundle: one clip per shot, gaps filled, an audio track when the file has
  one; `sources` mode bundles each shot's own file at its own rate.
- `get_gallery_metadata` summarizes an `.otioz` (tracks, clips with
  durations, members), and the web UI's job page draws it as a timeline
  strip with the `output:` reference of each clip's source one click away.

**Promote a draft**

- `rerun_job` and `POST /api/jobs/{id}/rerun` take `arguments`, variable
  overrides merged onto the stored job before admission: `rerun_job(id,
  arguments={"tier": "standard"})` promotes a draft, keeping its seed and so
  its staging, even a seed the template drew at run time (`best` re-stages,
  so it is a render of its own). An override changes the plan, so validate
  first; a bound acknowledgement is checked against the merged plan.

**Quality tiers and cost** (#1218, #1222, #1224, #1236, #1239)

- `tier: draft | standard | best` on six H3 templates moves canvas, steps
  and weights together through `presets`. `draft` is 4 steps on the standard
  canvas, about 30% less wall, same staging at the same seed; `best` is
  1344x768 on int8, about 1.7x standard.
- Estimates: a tier with no history of its own scales the default tier's
  observed figure; a child whose per-entry list comes from an earlier step
  says it is priced at the default count; a parent whose own steps are
  text-glue tasks is not partial; the fixed minutes of an entry are read
  from the entry its price came from. The MPS Music 3 row is 9.2 min
  (#1223).
- A matched chain's observed history is priced per segment, and an
  inherited chain figure scales by segments (#1305, #1306). A rerun with a
  null override of the seed variable draws a fresh seed, and resumed runs
  are left out of the observed basis (#1273). A run whose memory never grew
  records no job peak instead of the worker's resident size (#1288).

**Server and worker** (#1214, #1227, #1238, #1245, #1219, #1265)

- The host-RAM gate counts committed memory (anonymous + shared + the
  driver's device-mapped pages), not mapped checkpoint pages; two H3 jobs
  ran together at 42-51 GiB each on a 126 GiB host. Each tier declares its
  host RAM, a host too small is refused at validate, and servers on one
  host publish their claims to a shared folder under a file lock so they do
  not co-admit what the RAM cannot hold. The default folder must be the
  user's own and private; a shared one is named with `DW_HOST_CLAIMS_DIR`.
- The worker applies dw's PyTorch settings; `cudnn_benchmark: false` and
  `cudnn_deterministic: true` are the defaults, after same-seed runs on a
  two-card server diverged from autotuning while the other card was busy.
- A server restart records a tombstone for each job it dropped, so
  `get_job` says what happened instead of "unknown job".
- A CUDA out-of-memory that diffusers swallows while loading components
  fails the job naming the component, instead of "Adapter 'turbo' not
  present". A `release_models` step frees a warm worker's idle pipelines
  before its own model loads.

**Validation and variables** (#1215, #1228, #1247, #1249, #1250, #1253, #1259, #1271, #1302, #1303)

- Validation refuses what submit and run used to refuse late: an argument
  the server refuses at submit, an empty Music 3 lyric, an animatic past the
  4 GiB frame budget, a `result.file_base_name` an `output:` reference would
  refuse, a chain with variable segments beside `match_audio`.
- A braced `*_dtype` argument keeps its escape through a composed child;
  `torch_dtype` may be a dict of per-component dtypes.
- A bool-typed variable refuses a dict or list instead of folding it to
  true; a variable may be declared required with no default (the voice
  templates' `reference_audio`).
- `get_job_workflow`'s realized workflow drops `presets`, so a re-run keeps
  the folded values (#1234).
- Validate warns when `match_levels_lufs` is set where nothing reads it, and
  refuses an `export_timeline` result that is not `application/x-otioz`.

**MCP and guides** (#1237, #1240, #1257, #1264)

- `get_guide` serves the server, security and remote guides, so every link
  in a served guide resolves, and a section match ignores a heading's
  trailing parenthesised suffix. The workflow guide names
  `list_workflows` as the catalog index and links only feature templates.

**Security**

- A task's `filename` (`upscale`, `restore_faces`, `interpolate_frames`) is
  refused at validate and at run unless it is a plain name inside the
  model's repo (GHSA-ch56-2p9f-95cg).
- A step that wrote several files named each shot's `file` by the server's
  absolute path in `get_job`, `wait_for_job` and `step_end`; it is now named
  as `files` are (GHSA-5m72-m9g5-q8vp).
- A transcription `model_name` that arrives by `previous_result:` is checked
  against the location policy at run time, not only at validate.

**Compatibility**

- diffusers 0.44.0.dev0 refuses explicit sigmas on the H3 scheduler unless
  its config says how to read them. Every `refine_strength` and
  `refine_sigmas` step failed there; dw now states that its schedule is
  finished and restores the scheduler's setting afterwards.

**Fixes from the release review**

- A `duration_seconds` chain on the LTX template planned its last segment
  off LTX's 8n+1 grid and came up short; host-RAM claims were refused on
  every Windows folder; a chain repair with extra files beside the take
  said the take had no shots; a frame reader read wrong frames after
  `close()`; and a server test raced the claims folder.
- From the second review (2026-11-13): `narration_lines` counted frames by
  rounding up where the chain rounds, so about one narration in 300 planned
  a line more than the chain and was refused; an empty `script` cleared
  every pause; a `keystone_images` list longer than the plan fetched its
  surplus.

### 0.19.0

<!-- Drafted from v0.18.0..develop at release prep (2026-11-03). Paste into the GitHub release body once the tag has published: gh release edit v0.19.0 --notes-file ... -->

This release is about long H3 chains: two off-by-default ways to hold a
chain's look across its segments, a measurement that says whether the look
drifted, a LoRA that was probed against burn, and the skill lines that came
out of the probes. Alongside it, FLUX 3 Klein no longer loads a model it
never runs, and the web UI draws a chained step as its segments.

**H3 chain drift** (#1166, #1173, #1174, #1181)

- `latent_anchor`, an H3 `t2va`/`fl2va` argument, matches each segment's
  per-channel latent statistics to a reference clip before decode.
  `chain.anchor: "segment_1"` uses the chain's own first segment. It is off
  unless set, and the run logs one line per anchored call naming the source.
  The argument meets the media location policy at validate: a bare server
  path, `..`, `file://` or a loopback URL is refused there.
- `guide_noise`, a number in [0, 1), loosens every video guide on the step:
  cosine-tapered Gaussian noise from the guide's first frame to clean at
  its last, encoded once under the guide's seed. A seeded run repeats.
- A ten-segment, two-scene probe found the anchor best on a static scene and
  worst on a moving-camera arc, and guide noise alone the only arm that did
  not hurt the arc. No template or skill sets either yet; the H3 skill's
  `chains.md` says what the community reports agree on (#1167).
- Imagineer13's anti-burn LoRA is in the catalog as
  `minimax-h3/h3-antiburn`, marked `trial` (#1151, #1159). On a five-segment
  chain it held segment 1's skin, knit and wall where the unaided chain had
  burnt by segment 5.

**Measuring drift** (#1152, #1160, #1139, #1158)

- `compare_outputs(names, texture_bands=true)` reports the RMS texture
  energy per output per moment in three wavelength bands, fine (2-8 px), mid
  (8-32 px) and coarse (32-128 px), on luma and both chroma differences,
  over one shared crop, with ratios to the baseline. One name is allowed,
  so a chain's own segments can be read across. It is a measurement, not a
  score; the guide's *Texture bands* section says how to read it.
- `get_gallery_metadata` carries `pcm_sha256`, a SHA-256 of the decoded
  samples, with `sample_format` and `frames`, for any file with a
  soundtrack: an identity check for audio over MCP.

**Assessment fixes**

- A `stills_to_video` clip's silent track no longer raises `near_silent` or
  mono-duplication warnings, `assess_output` no longer reports
  `shot_dead_air` on its shots, and a cut whose shots are all silent by
  design no longer warns near-silent (#1161, #1162, #1163). One predicate
  decides it everywhere.
- `shot_span_overrun` findings carry severity `warn`; `seam_hole` leaves
  `rules_applied` when it was skipped on every seam (#1179).
- `face_drift` measurements and findings name the shot's index, frames and
  times (#1165), and the `script-to-video` skill says what to do on one
  (#1178).
- `check-script` no longer counts a compound Whisper closed that the script
  wrote open ('candle crumbs' / 'candlecrumbs') against line similarity
  (#1172).

**FLUX 3 Klein** (#1168)

- Loading Klein on an empty 24 GB card no longer runs out of memory: the
  pipeline loads only its four components, not the repository's 18.8 GB
  prompt upsampler, and `configuration.remove_blocks` pops the upsampler
  block off the modular graph. The step cache keys follow the names.
- The `controlnet` template passes Canny's thresholds beside `image`, where
  the detector reads them.

**Fixes found on the templates** (#1201)

- `validate_workflow` refuses a `model_name` the hub says does not exist,
  at `model_name`, instead of passing it to fail mid-run. An offline or
  timed-out lookup stays unknown, and `sizes=false` skips the hub.
- `gather_images` loads an `asset:` or `output:` entry in `urls` from disk,
  the way `gather_videos` already did; a URL with a scheme still goes
  through the outbound fetcher, so `file://` stays refused.
- Marigold depth and normals predictions save as images (depth under its
  Spectral colour map, normals as RGB), and the step progress wrapper
  passes a pipeline's own `progress_bar` keywords through.
  `templates/surface-normals` names `prs-eth/marigold-normals-v1-1`; the
  repo it named never existed.
- The MMAudio sound-effects decoder no longer fails to build with "Tensor
  on device cpu is not on the expected device meta!" when transformers'
  meta-init patch is live.

**Skills**

- `minimax-h3`: splitting a short line into two `<d>` blocks removes the
  lead-in; action prose between blocks is not a pacing rule (#1180, #1184,
  #1185). `check-script` takes each block's contents, never the prose between.
- `cinematography`: one light phrase per value in the LTX-2.5, H3 and Klein
  compile tables (#1142); six named moves measured per video family (#1148).
- `series-episodes` keeps cast portraits with an extensionless asset name
  (#1154); the sitcom multicam master sets `move: static` (#1157).

**Web UI and docs**

- A chained step draws its segments: the count when the definition gives
  it, what each seam carries, and the running segment while the job runs.
- The job page shows a model download's progress while a load pulls a
  repo: the bytes so far and the rate, or how long no bytes have come.
- A workspace named in the URL that the cached listing lacks is refetched
  once before the UI decides it is gone.
- Every guide had an accuracy and concision pass, with page screenshots in
  the README and SERVER guide. The workflow schema's `$id` names this
  repository, and the HTTP API's OpenAPI document and the schema are linked
  from the docs.

### 0.18.0

<!-- Drafted from v0.17.0..develop at release prep (2026-11-01). Paste into the GitHub release body once the tag has published: gh release edit v0.18.0 --notes-file ... -->

This release has two halves. One is directing: a shared vocabulary for the
camera and the look, compiled into each video family's own caption format.
Alongside it come storyboards and a timed animatic before any video is paid
for, and a check that a recurring face stays the same person across shots.
The other is packaging: dw now runs from a Docker image, the first step
toward making it something you install rather than build.

**Docker** (`docs/DOCKER.md`)

- `docker/compose.yaml` runs the server, web UI and MCP endpoint on a Linux
  box with an NVIDIA GPU (driver 580 or newer; CUDA 13). The image carries
  Python, torch and dw. From this release on, each release publishes it to
  Docker Hub as `dkackman/diffusers-workflow:<version>` and `latest`. Set
  `DW_IMAGE` in `docker/.env` to run that instead of building locally.
- diffusers keeps following GitHub main. It lives in a small venv on a
  volume, layered over the image, so the Models page's update button works
  as it does on a native install. A restart never moves it, a new image
  reinstalls the commit you had, and a broken HEAD falls back to the copy
  of diffusers built into the image so the server still starts.
- `bash docker/init-env.sh` points the container at the directories a
  native install on the same box already uses: the workspace, the Hugging
  Face cache (quantized cache included), the compile caches and settings.
  Each is mounted at its own path, so runs, downloads and compiled kernels
  are shared both ways. `docker/switch.sh docker|native` swaps between the
  container and the systemd unit.
- Inside the container the server always has a token: `DW_API_TOKEN`, or
  one generated on first start and kept. The token never goes in the log;
  `entrypoint.py login-url` prints a `/?token=...` link, which the web UI
  now accepts. It saves the token, then
  clears it from the address bar.

**Camera and look, per family** (#1142)

- The `cinematography` skill is a closed vocabulary of six axes: shot size,
  move, lens, light, era and tempo. Each value has the one sentence it
  becomes in H3's, LTX-2.5's, Kandinsky 6's and FLUX 3 Klein's own caption
  formats. A shot list can say `move: dolly-in` and mean the same thing on
  every family. An unset axis is left to the model.
- Named grades applied after generation, on the CPU: `noir`, `teal-orange`,
  `70s-stock`, `vhs` and `bleach-bypass`. Each is an `apply_lut` palette
  followed by `film_grain`.

**Storyboards and animatics** (#1144, #1145)

- The `storyboard` skill draws boards on FLUX 3 Klein from a character
  reference, covers one moment from six camera positions, and hands boards
  to H3, LTX-2.5 or Kandinsky 6 as first frames.
- `stills_to_video` holds each still for a duration (one for all, or one per
  still) and returns a silent clip with a shot record per still.
  `templates/animatic` lays a scratch voice or music bed under the boards.
  It loads no model, so pacing and order can be checked before any video is
  rendered. Sizes are checked up front: over 600 s, 36000 frames, or a
  clip that would need more than 4 GiB is refused before it allocates.

**Shot documents, the fix ladder, and face drift** (#1143, #1146, #1147)

- `script-to-video` keeps its shot list in the prompt library
  (`<project>/shots`, one compiled `<project>/shot-NN` per shot). A revision
  recompiles only the shots it changed, and a later session picks the
  project up where it stopped.
- A wrong shot is fixed in a fixed order, cheapest first, each step with
  a cap: edit the region or repair the face, re-prompt with the seed kept,
  reseed, and then stop and ask, showing the attempts and what each one
  changed. H3 prompts get a lint checklist before a
  render (a missing `overall_soundscape`, an overfull beat, and so on).
- `analyze_face_drift` (`templates/face-drift-check`) scores sampled frames
  of each shot against a cast portrait with OpenCV's SFace. A shot whose
  median falls below the published same-person threshold is flagged as
  `face_drift`, and one with no face found as `no_face`. These are places to
  look before regenerating, not verdicts: a turned head scores low too.
- `series-episodes` gains a sitcom multicam grammar: a wide master held for
  the whole scene, a single per speaker, and cuts on line boundaries, never
  mid-word. `plan_cuts` places them from the transcript's line starts.

**Web UI**

- On the job page, clicking a step in the data-flow graph scrolls to what
  that step produced. A failed run draws the step it stopped in, red. The
  workflow's JSON is behind a toggle under the graph.

### 0.17.0

<!-- Drafted from v0.16.0..develop at release prep (2026-11-01). Paste into the GitHub release body once the tag has published: gh release edit v0.17.0 --notes-file ... -->

A release about fixing a good take instead of re-rolling it, and about
sound that is not the model's own. MiniMax H3 edits one region of a take
behind a mask, redraws a soft face and takes an explicit refine schedule;
LTX-2.5 pulls an alpha matte and colourises black-and-white footage; a
picture-synced sound-effects task (MMAudio) and a zero-shot voice clone
(Audio8-TTS) join the catalog as vendored ports that run no Hub code; and
every one-for-one video task now writes at its source's frame rate, exactly.

**H3 regional edit, face repair and refine schedule** (#1062, #1077, #1078, #1082, #1087, #1092, #1098, #1099)

- `templates/minimax/regional-edit`: an H3 step takes `source_video` and a
  `mask_image` or `mask_video` (white regenerates) with `refine_strength`,
  re-denoises the masked rows and writes every other row back to the source
  at each step, soundtrack held. The guide's *H3: regional edit with
  source_video and a mask* has the measured strength bands (0.9 replaces an
  object, 0.6 redraws a face); the `minimax-h3` skill routes "fix one region
  of a good take" to it (`references/regional-edit.md`). Validate and the call
  refuse the same things: a mask with no source, a source on a chained step,
  a size or frame-count mismatch, an all-black mask, a source whose frame
  count is off the `17n + 5` grid (the pipeline would snap it up over a
  padded source and the mask would drift).
- `templates/minimax/face-repair`: `crop_face_track` cuts the face out on H3's
  grid carrying the take's padded soundtrack, a t2va refine at 0.6 redraws it
  with `hold_audio` so the mouth stays on the speech, and `paste_face_track`
  puts it back at the source's frame rate. The crop refuses a window outside
  124-345 frames or a rate other than 24 before H3 loads.
- `refine_sigmas` on an H3 refine step gives the schedule as the sigma points
  themselves (first = `refine_strength`, last = 0, strictly decreasing as
  float32, finite, `num_inference_steps` = the point count), the guide's
  *Explicit refine sigmas*. A full-frame refine whose `width`/`height`
  disagree with the upscaled latents is refused at validate (#1087), and a
  single-file LoRA is priced as its file, not its repo (#1088).
- The `minimax-h3` skill gains the style pointer (`references/style.md`,
  #1070), the AISkills and odd-then-bridge probes recorded as "probed, not a
  rule" (#1072, #1103), the re-measured lead-in (#1089), and routes for the
  past-768p latent refine and for replacing a shot's own sound.

**Sound effects and voice cloning** (#1112, #1120, #1121, #1124, #1131-#1133, #1134)

- `generate_sound_effects` (MMAudio, vendored at a pinned commit with its
  Synchformer and DFN5B CLIP conditioning, decoder weights read from
  Kandinsky 6's safetensors) makes picture-synced effects for a clip and/or
  a prompt: `templates/video-to-sound-effects` and
  `templates/text-to-sound-effect`. Duration is the clip's (0.64-20 s), the
  model is trained around 8 s, noise-like output is warned about, and the
  output runs 7-25 dB hot: `match_levels` before mixing. The weights are
  CC-BY-NC and Apple research-only; `docs/ATTRIBUTIONS.md` lists them.
- `generate_speech` with `model_name: Edge0/Audio8-TTS-Realistic-0.6b` clones
  a voice from a short `reference_audio` (a path, an `asset:`, or an earlier
  audio step's output) and its `reference_text`; `templates/voice-clone` runs
  it. The model is a vendored port pinned to one revision; its Hub repo's
  code never runs. `attribute_voices` takes an audio step's output as a voice
  reference too (#1134).
- The vendored ports live in `dw/vendored/`, outside the architecture ratchet
  like `dw/community_pipelines/`.

**LTX-2.5: alpha matte, colourisation, and the source's frame rate** (#1064, #1079, #1080, #1090, #1106-#1109, #1114)

- `templates/ltx2/alpha-matte` (Alpha-Gen IC-LoRA) pulls a grey matte from a
  clip, one shot at a time (a hard cut leaks), with the decoders kept off the
  card; `templates/ltx2/restore-colorize` colourises black-and-white footage
  from a prompt that describes the clip, with its colour limit on low-rate
  and portrait sources documented.
- Every one-for-one template (`upscale-clip`, `refine-clip`,
  `refine-in-place`, `restore-deblur`, `restore-decompression`,
  `restore-long`, `face-repair`, `alpha-matte`, `restore-colorize`) writes at
  the source's frame rate (`frame_rate: "source"`), never relabelled to 24,
  and a fractional rate (29.97, 23.976) is written as its exact rational
  (#1109). `restore-deblur` and `restore-decompression` fit the clip to the
  model, then restore to the source's size.

**Cuts, phrases and the script check** (#1095, #1104, #1105, #1115-#1119, #1129, #1130, #1135-#1138)

- `analyze_phrases` times sung phrases from centre-weighted voiced energy,
  with no transcript, and `plan_cuts` takes its result: lyric lines pair with
  phrases one to one when the counts match (a disproportionate pairing is
  warned about) and are spread evenly when they do not, with the warning
  naming which way to move `min_gap_seconds` or `floor_db`. The music-video
  templates' README shows the Whisper-free chain.
- `transcribe_audio` marks Whisper's hallucinations: chunks of a near-silent
  clip (`silent`), its stock outro lines (`stock_phrase`), 5-6 word loops and
  duplicate overlapping chunks (`repetition`); `plan_cuts` and `check_script`
  leave suspect chunks out and say so.
- `check_script`: an untranscribed block crossing a shot seam is credited to
  each shot it covers (a shot too short to stand alone is folded into its
  neighbour, never dropped); a line's timing stays inside its shot; a take
  with no shots is one implicit shot for `unscripted_speech`; a looped
  room-tone bed is not untranscribed speech; speech outside a partial shot
  map is named in `rules_skipped`; an unheard line's clip is checked against
  its shot's end.
- `separate_stems` no longer shift-averages a clip shorter than the htdemucs
  segment, which clipped the stems 9-17 dB hot (#1130).

**Skills and composition** (#1093, #1100, #1122, #1125, #1123, #1126-#1128, #1091, #1096)

- `script-to-video`: cutaway and lead-in joins (`references/joins.md`), beat
  authoring and the beat review (`references/beat-review.md`), shared with
  `series-episodes`; `series-episodes` gains the dialogue/rest stem recipe
  via `separate_stems`, kept balanced for headroom.
- The story-forge lessons that held on lem (framing, no invented camera, no
  all-caps) landed as guidance in the `ltx-2.5` skill; the ones that did not
  are recorded as probed.

**Validation, server and security** (#1086, #1101, #1111, #1116, #1119, GHSA-hhfj-p9xj-xjmr, GHSA-75fh-g499-53cf, GHSA-9597-5qpq-55x6, GHSA-w9qv-2pg5-j79m, GHSA-75cg-7964-pjwx)

- A task step's `trust_remote_code`, `custom_pipeline` or `custom_generate`
  is refused at validate and again at `Task.run`, for every task; a `videos`
  list and the active result types are gated at validate; a reference error
  no longer names a server path.
- `for_each` refuses a literal cross-entry reference inside one group;
  `list_jobs` refuses a workspace that does not exist; a cached pipeline's
  minutes-long decode and a slow first pass are warned about as measurements,
  with no cause asserted.
- Python 3.12 or newer is required (#1084); the install scripts and
  classifiers say so.

**Architecture**

- `dw/media.py`, `dw/tasks/cuts.py`, `dw/tasks/script_check.py` and
  `dw/pipeline_processors/pipeline.py` each hand a concern to a companion
  module (`media_readers`, `cuts_lines`, `script_findings`,
  `pipeline_outputs`), and the regional edit's mask arithmetic moves to
  `h3_mask_cells` so the blocks never import their importer. The ratchet's
  module count rises 226 -> 236 for these and the new tasks; every other
  metric holds.

### 0.16.0

<!-- Drafted from v0.15.0..develop (7a0884ee). Paste into the GitHub release body once the tag has published: gh release edit v0.16.0 --notes-file ... -->

A release about reaching past a 24 GB card and about removing things from
a picture. MiniMax H3 refines to 1920x1088 in tiles, the plan prices every
weight a task step will fetch before a run is accepted, and the cost quotes
and VRAM ceilings for LTX-2.5 and Z-Image are calibrated against real runs.
A prompt-free object-removal task joins the catalog with a small inpaint
model beside it, and check-script is sturdier on looped, clipped and
repeated takes.

**H3 tiled refine to 1920x1088** (#1043, #1048, #1056)

- An H3 refine step takes `refine_tiles: {width, height, overlap}` and
  denoises an upscaled plate in feathered tiles on the 32 px grid, so a
  1920x1088 refine fits a 24 GB card. The tiles blend in latent space and
  the canvas decodes once; the soundtrack held from the base take is
  encoded once per refine, not once per tile. The guide's *Refining above
  768p in tiles* section is the recipe: 544p base, `upscale_h3_latents`,
  tiled refine on the 768p turbo LoRA, one decode (about 12 min on an RTX
  3090 for 124 frames).
- `upscale_h3_latents` caps at 1920x1088 (or 1088x1920) and validate
  refuses past it; references, guides, keyframes and `<Picture N>` are
  refused in tile mode; validate prices tile mode by the tile and the
  decode, not as a full-canvas denoise.
- Every pipeline step whose pipeline reports its own frame rate now hands
  its `videos` on carrying it, so `pair_audio` on an H3 base take fits the
  track at 24 fps instead of the 8 fps fallback. The guide's keep-the-544p
  recipe no longer asks for `result.fps`, which runs after the task.
- `analyze_seams` reports look measures (lightness, contrast, saturation,
  detail) at each seam beside the motion fields, so a re-roll can say
  which side stepped (#1031, #1042). The `script-to-video` skill says when to
  re-roll a seam (#1034).
- H3 dialogue shots drop the turbo LoRA, the enhancer writes spoken and
  sung lines as `<d>` blocks, and locked-frame lip sync is FL2VA with
  `hold_audio` (#985, #989, #992). `slice_audio` with `start_seconds` and
  `num_frames` keeps the frame length (#990). A one-segment H3 chain is
  bit-identical to a native run (#1046).

**Object removal** (#956, #973, #974, #946)

- `remove_object` erases a masked region with LaMa, prompt-free, and
  `templates/remove-object` and `templates/segment-and-remove` (SAM2 mask
  from a box or a label, then erase) run it. `segment` takes each box's
  best-rated SAM2 mask rather than its first.
- `models/z-image-inpaint` configures `templates/inpaint` with Z-Image
  Turbo for masked add-or-replace, a fraction of FLUX.1 Fill's 54 GB. The
  guide's *Erasing versus repainting a masked region* section routes
  between the two.

**Cost, downloads and admission** (#975, #977, #978, #981, #1037, #1038, #948, #954)

- A validate's `downloads_required` lists the Hugging Face repos and
  single files task steps fetch (`segment`, `remove_background`,
  `diffusion_upscale`, `transcribe_audio`, `check_script`,
  `generate_speech`, `attribute_voices`, `text_generation`,
  `image_to_text`, `judge`, the image processors, `upscale`,
  `restore_faces`, `remove_object`, `upscale_h3_latents`,
  `crop_face_track`, `interpolate_frames`, and facexlib's two weights),
  plus `load_components` repo overrides. Entries gain optional `filename`
  and `revision`; the OpenAPI document and the UI's types carry them.
- The validate plan passed back verbatim is a bound acknowledgement. A
  bound `acknowledged_cost` taken from a validate made before this deploy
  is answered 409 `downloads` when the workflow has one of these tasks and
  its repo is not cached: re-validate and resend the new `acknowledge`.
  The 409's rebind plan carries the observed estimate validate quotes.
- The observed estimate is the median of the newest runs, not the whole
  history, and an inherited quote pays the model load once across scaled
  steps. A task-only workflow's unknown estimate names why it is unpriced
  (`unpriced_reason`), and validate notes `vram_config_differs` when a
  step's offload or quantization differs from the calibrated template.
- Validate reports one VRAM error per projection. LTX-2.5's
  `upscale-clip`, `image-to-video`, `keyframes`, `two-stage`,
  `refine-clip` and `reference-sheet` declare calibrated `vram_estimate`s,
  so a 1080p or 481-frame request past a 24 GB card is refused at
  validate instead of running out of memory late in the denoise; the
  image-to-video default and the `ltx-2.5` skill move to 401 frames
  (#1050, #1052, #1053, #1054). `models/z-image` declares one over batch,
  width and height (#945).

**check-script and audio** (#953, #955, #959-#971, #1039, #1041)

- A looped cut is re-transcribed shot by shot when shots are known; a
  scripted loop keeps its first take and flags `transcript_loop`; a chunk
  repeating the previous span is discarded as `repeated_span`; a second
  copy of a line inside its matched words is `unscripted_speech`; audible
  untranscribed sound between two lines, and after the last one, is
  reported and placed in the shot holding most of it; a clipped tail is
  judged against the line's loudest window, so a score bed is not a clip.
- `separate_stems` warns `stacked_vocals` over layered-stereo spans of the
  vocal stem (#947). `normalize_audio(limit)` warns when the limiter works
  mostly on one shot of a cut, and reads a saved cut's manifest shots when
  given its path.

**Server, worker and validation** (#928, #944, #949, #950, #951, #952, #957, #972, #976, #993, #995, #996)

- A worker whose CUDA context a device-side assert poisoned is recycled
  instead of answering every later job with the same error. A pulled card
  in a `--devices` list no longer stops the server: it starts on the cards
  present and warns. `scripts/dw-serve.service` sets
  `RestartPreventExitStatus=2` so a refused configuration stops the unit
  rather than looping; reinstall the unit to pick it up.
- A file of a run with no recorded role lists as intermediate when in
  `intermediate/` or read by a later run; manifest roles are stamped on
  the job at finish so history serves what a live job did; a deleted
  workspace's job rows stay resolvable by id.
- Validate refuses a bare relative media name that resolves nowhere,
  naming `output:<name>` for an own output; an unknown argument is
  reported as itself; a document error no longer hides an unknown argument
  in the same call; no undertrained-LoRA warning on a null LoRA whose steps
  were raised.
- A redirect hop the outbound guard refuses now names the target and the
  URL asked for, so a refused hop reads apart from an upstream error
  (#1055).

**Web UI**

- The flow view routes column-skipping edges in lanes and merges same-pair
  labels. The jobs page filters follow the URL hash. Jobs and models list
  the day (with the year only when it is not this one) and give the exact
  timestamp where it matters. undici 8.12.3.

**Engine structure**

- The task-weights hook path is acyclic (`validate_weight_name` in
  `dw/security.py`, processor weights registered into the task registry),
  and `transformers` no longer loads into the server's validate path.
  `dw/plan_downloads.py`, `dw/tasks/script_take.py` and
  `dw/pipeline_processors/mag_calibration.py` split out of their parents;
  `docs/ARCHITECTURE.md` names each seam.

**Dependencies and deploy**

- No dependency floors changed. The engine changes in this release need a
  server restart (the persistent worker) after deploy.

### 0.15.0

<!-- Drafted from v0.14.0..develop (0c4ed5ea). Paste into the GitHub release body once the tag has published: gh release edit v0.15.0 --notes-file ... -->

A release about speed for MiniMax H3 and a new image family. H3 now runs
sparse attention by default, 2-4x faster per step than plain attention and
6-20% faster than `sage_hub`, with no extra install and equal quality on
Don's judging. FLUX 3 Image Klein joins the catalog with its own templates
and skill. It also closes a remote-code hole in `speech_generation`.

**Sparse attention for MiniMax H3** (#931, #932)

- A new `attention_backend: "sparse"` runs H3's generated-video attention
  through comfy-kitchen's Sol-Attn kernel. Text, references and audio stay
  exact. It is the default on every H3 template, routed by top-k 0.15
  (`sparse_topk`), with `sparse_tau` as the alternative routing.
  - Against plain attention it is 2.2-4.4x faster per step on an RTX 3090.
  - Against `sage_hub`, on the H3 quality-ramp rungs, it is 6-20% faster.
    The L5 cinema final runs in 23.9-25.5 min, against 29.7 on sage.
  - Don judged faces, skin and draft-to-final staging equal or better on
    three seeds.
- It needs CUDA with compute capability 8.0+. Anywhere else (mps, cpu, an
  older card) H3 runs dense instead of failing. On mps and cpu
  `validate_workflow` warns `sparse_attention_fallback`; on an older card
  or a CUDA box missing the kernels, the run says why it went dense.
- Sparse moves details against dense and sage (same shot, different set
  dressing), so the `minimax-h3` skill's quality ramp keeps a draft and its
  final on one backend. The ramp's TV and cinema paths now run sparse; the
  sage B3 -> P1 pair stays as the fastest cached cinema final.
- `/api/health` lists the attention backends the server can run, and the
  web UI's `attention_backend` fields are dropdowns of that list.
- A component that pins a backend keeps it under a pipeline-level
  `sparse`, with a warning, and the run log names sparse's routing.
- lightx2v's Turbo-SLA LoRA was evaluated and not adopted: top-k routing
  gives the same result on the existing turbo LoRA (#932).

**FLUX 3 Image Klein** (#930)

- Templates for text-to-image, upsample-then-generate, image edit,
  multi-reference and layout-with-boxes, plus the model entry and a
  `flux3-klein` composition skill.
- `text_generation` gains `chat_template_kwargs`, a `revision`, a list of
  images, and a `system_prompt` read from a Hub repo file at a pinned
  commit (anonymous, public files only, size-capped). Its `generate_kwargs`
  are filtered, and `custom_generate` / `trust_remote_code` need trusted
  workflows.

**Security**

- `speech_generation` passed a workflow's `generate_kwargs` and
  `forward_params` to the model's `generate()` unfiltered, so an untrusted
  workflow could set `custom_generate` / `trust_remote_code` and run code
  from the Hub. Both are now refused unless workflows are trusted, before
  the model loads. Every release through 0.14.0 is affected.

**Dependencies and deploy**

- New core dependency: `comfy-kitchen>=0.2.38,<0.3` (Apache-2.0). Linux and
  Windows get the compiled CUDA/HIP kernels; macOS gets a pure-Python wheel
  and runs H3 dense. `scripts/deploy.sh` reinstalls on the pyproject change.

### 0.14.0

<!-- Drafted from v0.13.0..develop (7b72a7de). Paste into the GitHub release body once the tag has published: gh release edit v0.14.0 --notes-file ... -->

A release about what a run is and what it will cost. Gallery files say
whether they are a final or an intermediate, anything can carry a note, and
runs copy between workspaces. The cost estimate scales with steps, canvas
and frames instead of quoting a flat figure that was up to 12x off, and a
queued job waits for host RAM rather than being OOM-killed.

**Roles and notes** (#855-#858)

- Gallery files are tagged final or intermediate (inferred when a workflow
  doesn't say), and the gallery opens on finals. A run lists what it was
  Made from.
- A file a later run in the workspace read, through `output:` or an asset
  kept from it, lists as intermediate, so a project's shots, narration and
  score step aside once the cut that uses them exists. A step that sets
  `result.role: "final"` stays final. The `script-to-video` and
  `series-episodes` skills have ingredient workflows declare
  `"role": "intermediate"` (#928).
- Runs, files, assets and workspaces take an optional note: `note` on
  `run_workflow`, `upload_asset` and `keep_output`, and MCP `set_note`.
  Every listing carries notes; the web UI edits them in place as Markdown.
- Starring a file keeps it. A rerun records the job it reran (`rerun_of`).
- `copy_to_workspace` copies whole runs, with manifests, and asset-library
  entries into another workspace (#853, #859, #860).

**Cost and host RAM** (#866, #869, #881)

- The estimate scales as steps x canvas x frames against the template's
  defaults (`basis: "derived"`, `scaled` names the axes). Any other driver
  that moves keeps the figure and sets `low_confidence`; H3 adds weights,
  LoRA, attention and cache as drivers. On the H3 matrix it lands within
  30% (B3->L5: 32.3 min quoted, 29.5 run), and an inline copy prices
  within 2% of its template (#906-#908, #915, #916, #921).
- A queued job is held at dispatch while its projected host-RAM peak won't
  fit, and stays `queued` with `waiting_for` and a `queue_wait` event. It
  is never held with nothing else running. On a 125 GB, 2x 3090 host a
  second int8 H3 job waited ("needs ~87 GB, ~57 GB free") while two int4
  jobs ran at once (#909, #910).
- An OOM kill now takes the newest dispatch, not the earlier job (#881).

**Timing and caches** (#867, #868, #905)

- Manifest entries carry per-step timing (`first_pass_s`, `pass_s`) and
  step-cache skip counts (`cache_stats`). A `first_pass_slow` warning names
  a warm pipeline's slow first pass (#924: 202 s against 37 s/pass).
- Validate warns on acceleration that can't pay off or won't run: a cache
  on a short schedule or with no transformer to attach to, `fullgraph`
  with a cache, a CUDA-only attention backend, and an unbraced type name
  under a `*_dtype` key (#887, #904, #926).
- The plan fingerprint and step cache key only on what changes the output,
  so metadata edits and `12.0` vs `12` no longer miss the cache (#905,
  #911).
- Every H3 template exposes `attention_backend` and `cache` (#883, #884).
  MagCache calibration now reports its ratios on H3 (#927); with them,
  MagCache 0.06 ran the cinema final in 18.1 min, 39% under L5 (#875).

**H3 quality ramp** (#861, #862, #882)

- The `minimax-h3` skill has measured draft -> final rungs. TV: L1 (~5.4
  min) -> L7 (~7.2 min), changing only `weights_dtype`. Cinema: B3 (~12.9
  min) -> L5 (~29.5 min), changing only steps. Staging carries at the same
  seed; the skill says what to approve at each tier.
- A proven LoRA catalog entry decides which H3 step an adapter fits,
  ahead of its filename (#870, #888).

**Compare, sweeps and check-script** (#871, #872, #919-#925)

- `compare_outputs` puts 2-4 outputs side by side with PSNR/SSIM; the web
  UI's Compare page plays them in sync and lists the differing arguments.
  The workspaces guide has a Running a sweep section.
- check-script refuses a wrong shot name at validate, adds
  `unscripted_speech` and `speech_not_transcribed`, and levels its input
  so the verdict no longer depends on loudness.

**Web UI**

- A running-jobs chip, a tab title that tracks the running job, measured
  run times on cards, drag-and-drop upload, and keyboard culling in the
  gallery.

**Fixes**

- `cancel_download` stops queued files and shows `cancel_requested`
  (#899); a model download records `refs/main`, so it reads complete.
  `cancel_job` takes effect during a load (#892).
- A kept asset keeps its lineage and its job survives the workspace's
  deletion (#902, #913, #917, #918).
- `get_gallery_metadata` measures an image, and `include_workflow=false`
  omits the embedded workflow (#922).
- An inline copy of a list-driven template is no longer quoted the
  template's default-length price unscaled.
- The host-RAM gate no longer under-projects a list-driven run whose peak
  grows with the list.
- Whole-module `compile: {fullgraph: true}` no longer fails at the first
  denoise step after the timing hook.
- FasterCache runs on FLUX.1-dev (#897); denoise time on mps is no longer
  billed to decode (#896).
- The gallery's sort no longer stalls each keystroke on a large library.

**Dependencies and deploy**

- No dependency floors changed.
- `scripts/dw-serve.service` sets `OOMPolicy=continue`, so one worker's
  OOM kill no longer stops the server. Reinstall the unit to pick it up.
- The jobs history gains a `memory_key` column, migrated on start.

### 0.13.0

<!-- Drafted from v0.12.0..develop. Paste into the GitHub release body once the tag has published: gh release edit v0.13.0 --notes-file ... -->

A web UI release. Typing a reference opens a searchable picker over what
it can name: assets, prompts, earlier runs' files, for_each items and
packaged sub-workflows. A browse dialog picks a file by its thumbnail. A
workspace's pages now show the workspace, not every example, and the
gallery stops hanging on a folder of videos.

**Reference picker** (web UI)

- `asset:` in any field that takes a reference lists the asset library,
  with thumbnails and the library each file comes from. `prompt:` lists the
  prompt library, searched through text, tags and description. `output:`
  lists what earlier runs wrote, newest first. Search matches every word
  anywhere in the name, so `asset:pri` finds `cast/priya.png`.
- An empty field lists the reference prefixes on ↓. Two letters that start
  a prefix offer it, and picking one carries on into that library.
- Inside a step, the list also offers `item:` and `item:<field>` in a
  for_each step, and `gather:<step>` and `previous_result:<step>@<entry>`
  for earlier for_each steps. These come from the editor's own dangling-
  reference rules, so nothing it offers is then flagged. A sub-workflow
  step's path offers the packaged fragments as `builtin:` names (new
  `GET /api/builtin-workflows`).
- A browse button on media inputs and asset or output fields opens a
  thumbnail picker with two tabs, Assets and Earlier runs. It can pick an
  output's `latest` form, so a later stage follows the newest run.
- The gallery thumbnail route accepts `asset:` names too.

**Workspaces** (web UI)

- A workspace's Workflows page lists its own workflows. The read-only
  examples are a link to the shared Examples page.
- A workspace's Assets page lists its own assets plus the shared assets its
  workflows use. Each asset names the workflows that use it (`used_by` on
  `GET /api/assets`).
- A new workflow picks which workspace it saves into, and starts blank or
  from any example. New from lands on the same form.

**Gallery and media**

- Grids show a video as its first frame, a lazy thumbnail with a play
  badge, not a `<video>` per tile. With 310 clips the gallery used to
  hang.
- MP4 outputs are remuxed to faststart, so a browser shows a frame without
  fetching the file's tail. Existing outputs are untouched.

**Caches** (#838-#842, #844, #847)

- Clearing a cache holds the job queue rather than racing a job that
  starts. Orphaned staging directories are swept. The scan is memoized and
  rescans log quietly.
- The quantized cache key carries a `KEY_VERSION`, and the startup sweep
  deletes entries from any other version. This frees entries that could
  never be hit again (about 166 GB of H3 entries on one server). Entries
  record their component name.
- `get_server_info(cache_entries=true)` lists the quantized cache's
  entries. The caches table shows "0 bytes" for an empty cache.

**Fixes**

- A step whose scheduler sets only a `shift` opens in full view. Every H3
  template's step was stuck in the compact view.
- `plan_cuts` takes the fallback song length from non-suspect chunks, so a
  hallucination over the fade-out no longer stretches the plan (#843).
- The MiniMax H3 4-step Ref2VA v0.1 turbo LoRA is recorded in the catalog
  as a trial (#824).

**Dependencies and deploy**

- Floors raised to current releases: torch 2.14.1, transformers 5.19.0
  (the `!=5.17.0` exclusion goes with it), accelerate 1.15.0, peft 0.21.2,
  fastapi 0.143.0, mcp 2.3.0 and the rest. diffusers stays `>=0.40.0`.
  huggingface-hub stays `>=1.33.0`, because every PyPI diffusers caps it
  below 2.0. dw itself works on hub 2.x.
- The gated-model login hint is now `hf auth login`. huggingface_hub 2.0
  drops `huggingface-cli`.
- `deploy.sh` reinstalls until an install succeeds, refreshing diffusers
  from git first. It also carries on with the pulled copy of itself when
  the pull changed it, so one deploy is enough.

### 0.12.0

<!-- Drafted from v0.11.1..develop. Paste into the GitHub release body once the tag has published: gh release edit v0.12.0 --notes-file ... -->

A cold-start release. Opt in and a quantized model's second cold load
skips the bf16 read and the quantize: MiniMax H3 loads in 19 s instead of
113 s on an RTX 3090. The caches that build up on a server's disk now have
a page, and the music-video cut planner stops treating Whisper's
hallucinations as lyrics.

**Quantized-component cache** (#815, #825, #826, #827)

- `DW_QUANTIZED_CACHE=1` keeps each SDNQ on-the-fly-quantized component on
  disk (safetensors plus JSON, under `<HF_HOME>/dw-quantized` or
  `DW_QUANTIZED_CACHE_DIR`) and reads it back on the next load of the same
  key. Measured on an RTX 3090: H3 cold 112.7 s -> 18.7 s, warm 67.5 s ->
  4.0 s. An H3 configuration holds about 43 GB.
- It covers a modular pipeline's `load_components` (H3) and a component
  loaded on its own through `from_pretrained` (LTX-2.5's transformer and
  its Gemma text encoder, saved under their own tensor names so they load
  back). A hit is placed on the config's `return_device`.
- The key pins the snapshot commit, the quantizer config and the sdnq,
  diffusers, transformers and torch versions; a save is refused when it
  would leave less than `min(50 GiB, 10%)` free, and a `quantized_cache`
  job event names every hit, miss, save and skip with its reason. The cache
  never fails a job. Off by default; docs/QUANTIZATION.md has the details.

**Disk caches** (#828, #832, #833, #834, #837)

- `GET /api/caches` lists dw's caches of derived data - `inductor`
  (`torch.compile` kernels), `triton` (SDNQ's jit and autotune kernels)
  and `quantized` - with size, files, last use and the volume's free
  space; `DELETE /api/caches/{name}` clears one, refused while a job runs
  or a download is active. The quantized cache lists its entries and
  `DELETE /api/caches/quantized/entries/{id}` removes one.
- The web UI's Server page has a Caches panel for the same, asking before
  a clear and quoting what the clear costs. `get_server_info` carries the
  list for an agent.

**Transcription and cuts** (#822, #823)

- `music-video-cuts` transcribes the vocal stem rather than the full mix,
  so an instrumental intro no longer folds into the first word. Chunks
  that are silent, overlong, wordless or a repetition loop are marked
  suspect; `plan_cuts` leaves them out and warns once per run.
- `get_gallery_metadata`'s envelope takes `interval_seconds` (0.05 to
  3600, default 1.0) so an agent can place a cut to a frame. More than
  2400 bins is refused unless the default interval would give more.

**Fixes**

- The inherited cost estimate is re-priced linearly when an inline
  workflow runs more steps or frames than the template it came from,
  instead of quoting the template's number (#821: a 7x under-quote); the
  estimate carries `scaled` (why) and `low_confidence` (#851).
- `assess_output` shot findings carry `index` and `start_frame`, so a
  repeated shot name is unambiguous (#835).
- `dialogue-short` and `music-video` expose `match_levels_dbfs` (#836).
- A default cache root that appears after the server starts is marked,
  so `triton` stays clearable after the first run (#837).
- `deploy.sh` restarts a `dw.serve` run as a loaded launchd daemon on
  macOS.
- A component's `attention_backend` pin stays on that component. diffusers
  also made it the process-wide default, so after an H3 run with
  `attention_backend=sage_hub` the worker sent every later model through
  sage, and Music3 failed with `Unsupported head_dim: 256` (LTX's attention
  mask is refused the same way). Music3 and LTX templates need no pin of
  their own.

### 0.11.1

<!-- Drafted from v0.11.0..develop. Paste into the GitHub release body once the tag has published: gh release edit v0.11.1 --notes-file ... -->

A speed release. The unquantized FLUX templates run about 3.5x faster on
a 24 GB card, Z-Image Turbo about 2.6x, a LoRA scale or scheduler shift
change no longer reloads the model, and switching workflows keeps the
models the next one shares. Every number below was measured on an RTX 3090;
the placement tables are in docs/RECIPES_24GB.md.

**Workflow speed**

- The 14 unquantized FLUX templates and `models/flux-krea` stream the
  transformer block by block from pinned host memory (`group_offload`)
  instead of `offload: "sequential"`: a 25-step 1024x1024 image takes 78 s
  instead of 273 s (1.5 s/step against 10.8), with 6 GB of VRAM to spare -
  enough for the 4-image batches `offload: "model"` runs out of memory on.
  It holds ~22 GB of pinned host RAM per loaded FLUX pipeline.
- Z-Image Turbo (`models/z-image` and the MiniMax portrait steps) takes
  `offload: "model"`: four 960x544 images in 41 s instead of 107 s.
- The four MiniMax-H3 family baselines expose `attention_backend` (null by
  default; `sage_hub` measured about 30% faster per step on a 3090; it needs
  the `kernels` package and `DIFFUSERS_TRUST_REMOTE_KERNELS=true`, see
  docs/ACCELERATION.md). LTX-2.5 cannot use sage attention (its attention
  mask is refused).
- A LoRA `scale`/`alpha` change or a scheduler `shift` change re-applies on
  the warm pipeline instead of reloading it. Removing an alpha or shift still
  reloads, and a `pipeline_reference` runs at the referenced step's own values.
- Switching workflows in the worker keeps the warm pipelines the next
  workflow loads anyway, instead of releasing everything first.
- `restore_faces` builds its face helper once per run instead of once per
  frame, and picture frames decode with libav threading, so video inputs
  process faster.
- Catalog defaults corrected: compose-workflows video steps run 5 steps
  (was 20) and the prompt-weighting schnell workflow runs 4 steps at guidance
  0 (was 20).
- The six 9-step minimax ref2va templates drop a dead `first_block` cache,
  and minimax/shots-batch drops its `release_pipeline`: a no-op inside the
  run, but it unloaded H3 at job end, so H3 now stays resident after a
  shots-batch job, which is the win.

### 0.11.0

<!-- Drafted from v0.10.0..develop. Paste into the GitHub release body once the tag has published: gh release edit v0.11.0 --notes-file ... -->

A short range. MiniMax H3's keyframe templates move to a 4-step turbo
LoRA that halves a long take's render time, music videos hold each shot's
audio slice by default and can give each entry its own singer, cost
estimates reach inline workflows, and `torch.compile`'s kernel cache now
survives a reboot. Under the hood, the #790 refactor brought every module
and function back under the architecture ratchet.

**MiniMax H3** (plugins/dw/skills/minimax-h3, workflows/templates)

- The nine T2VA/FL2VA templates default to lightx2v's 4-step v1.2 turbo
  (`num_inference_steps` 5, shift 6/3) at 960x544 and 1344x768: on a
  345-frame take, ~7.3 min against 14.6 min for the 8-step file it
  replaces. Ref2VA templates stay on 8 steps; there is no tested 4-step
  Ref2VA file.

**Music video and cuts** (docs/TASKS.md)

- `music-video` holds each shot's audio slice by default; measured 0.00 s
  sync offset on 8 of 8 shots against up to 1.37 s with the reference
  alone (#808). `hold_audio` is declared (null) on it and the
  `match_audio` chains (#795).
- `for_each` items take an optional field with a default, so a
  music-video entry may carry its own singer (#801, #809).
- `plan_cuts` divides a split sung scene's lyric across its pieces by
  aligned word times (#805).
- New `measure_sync` task cross-correlates a shot's audio against its
  source slice (#802); new `relevel-clip` utility template, named by the
  clip warning (#794).
- `assess_output` runs the whole-file level rules (`full_scale`,
  `near_silent`) (#807); no `level_spread` warning when a later
  `pair_audio` replaces the track (#800).

**Planning and validation**

- An inline workflow is priced by pipeline identity, inheriting the
  catalog basis and warning where offload, quantization or frames differ
  (#797); the field-shift check covers derived and per-entry estimates
  (#796).
- Validation refuses an `image`/`last_image` argument fed
  `previous_result:` of an earlier video step (#813).

**MCP and server**

- `list_assets` takes `limit` (newest first), `prefix`, and reports
  `total` (#798).
- `save_prompt` accepts a plain string (#806); `wait_for_job` falls back
  cleanly on a client timeout and a running job reports `finished_steps`
  (#792, #799).

**Acceleration** (docs/ACCELERATION.md)

- `TORCHINDUCTOR_CACHE_DIR` defaults to `~/.cache/dw/torchinductor`, so
  compiled kernels survive a reboot instead of living in `/tmp`.
- `.env.example` documents the environment knobs dw reads; copy it to `.env`
  (loaded at import, before torch) and restart the server after editing.

**Web UI**

- Per-card VRAM bars in the header, status popover and server page.
- Step and job durations on the job page, the log and the jobs list.
- The job page shows where each step's time went (load, encode, denoise, decode, save; "cached" when the pipeline came from the worker cache) and the job's peak host RAM where the server reports it.
- The sidebar marks the open workspace; each workspace has its own hue.

**Maintenance**

- #790: `task.py` split by family, the H3 block classes moved to module
  level, task argument rules moved to `dw/task_problems.py`, and one
  `iter_steps` walk for every validation pass. CI runs the ratchet first
  so a test failure can no longer hide it.
- UI dependencies: vitest 5, monaco-editor 0.57; the lockfile update
  clears the `source-map-js` and `postcss-selector-parser` Dependabot
  alerts.

### 0.10.0

<!-- Drafted from v0.9.0..develop. Paste into the GitHub release body once the tag has published: gh release edit v0.10.0 --notes-file ... -->

A large range: the server runs one worker per GPU, the task library grows
by a dozen finishing, face, window and music-video commands, MiniMax H3
gains held audio, guide clips and refinement, Kandinsky 6.0 is onboarded,
and the task registry owns argument domains and coercion. One upgrade-order
note: restart the server after `update_diffusers`, and Kandinsky 6 needs
diffusers from git `main`.

**Multi-GPU servers** (docs/WORKER_GUIDE.md, docs/SERVER.md)

- `--devices` starts a persistent worker per card; a VRAM-aware dispatcher
  with backfill and cache affinity routes each job, and a declared
  `vram_estimate` is admitted against the pool's largest card (#675, #676,
  #677, #685).
- `get_health` and `get_memory` name the workers per card; `get_memory` and
  `clear_memory` take a `device`; a job records its device ordinal and card
  in `get_job`, `list_jobs` and the UI (#677, #678, #682, #777).
- A cancel sent between dispatch and the worker's start lands, and a
  cancelled queued job leaves no bookkeeping behind.
- `get_memory` splits host RSS into anonymous and file-mapped pages (#709).

**New tasks** (docs/TASKS.md)

- Finishing: `grade` tonal controls, `sharpen`, `film_grain`, `apply_lut`
  from a strictly parsed `.cube` (uploadable, listed as kind `lut`) or an
  in-memory palette, with alpha kept through every one (#633, #634, #635,
  #636, #775).
- Faces: `crop_face_track` follows one face and records its track;
  `paste_face_track` pastes a repaired crop back, feathered (#622, #623).
- Long video: `window_video` and `join_windows` process a clip in
  overlapping fixed-length windows, range-read with a uint8 join;
  `fit_to_model` and `restore_to_source` take a clip to a model's grid and
  back (#628, #629, #631, #632, #780).
- Music video: `analyze_beats` (onset/DP tracking with anchor calibration),
  `plan_cuts` (a cut list from lyrics and beats on the render grid),
  `trim_video`, `separate_stems` (htdemucs) and `ingredients_grid` (#604,
  #607, #625, #626, #627).
- `check_script` compares a take's transcript to its expected lines,
  shot-aware, discarding words heard over silence and Whisper repetition
  loops; `templates/check-script` retires the by-eye check (#643, #644,
  #645).
- `transcribe_audio` resumes after a mid-clip stop and trims word bounds to
  waveform energy; `attribute_voices` handles zero-length and split lines
  (#617, #661, #672).

**MiniMax H3**

- `hold_audio` generates video to a held soundtrack; the music-video and
  `match_audio` chains hold their track instead of referencing it (#618,
  #619).
- `guides`: clips held as condition rows on t2va/fl2va, with `"audio": true`
  and guide continuity across chains; guides are charged in the VRAM
  projection (#648, #649, #650, #779).
- A refine schedule block with `refine_strength`, its sigma grid and VAE
  chunk sizes pinned to diffusers (#620, #770). Width and height declare
  their multiple-of-32 constraint (#789).
- The dialogue-probe audit (docs/audit) refuted the five H3 dialogue rules
  it tested (#640).

**LTX-2.5**

- `LTX2RefinePipeline` and `templates/ltx2/refine-in-place` with lem-tuned
  strength ladders; `face-repair` and `restore-long` templates; both 2x
  templates fit and restore (#624, #630, #632, #638, #639).

**Kandinsky 6.0** (#663)

- `templates/kandinsky6/` text-to-video, image-to-video and
  generate-and-upscale (Lite-distill + tiled SR, 24GB), the `kandinsky-6`
  plugin skill. Needs diffusers from git `main` (`Kandinsky6*` is in no
  release yet); not on Apple Silicon (the VAE decode keeps MPS memory per
  tile).
- `update_diffusers` / `POST /api/system/diffusers/update` now really
  replaces a git install whose dev version string is unchanged; install.sh
  and install.ps1 do the same. Restart the server after an update: admission
  still checks class names against the server process's old import.
- A completed model download on huggingface_hub 1.33 is no longer reported
  `failed`.

**Validation and the task registry**

- `@register_command` declares a task's argument domains, choices, static
  checks and media arguments; `whole_number` and `real_number` are the one
  numeric coercion in `dw/tasks/`, so a value is refused at validate and at
  run or at neither (#773, #774, #775).
- Literal `ingredients_grid`, `select`, `film_grain`, `join_windows`,
  `apply_lut`, `plan_cuts` and `check_script` arguments are refused at
  validate at their argument path (#639, #646, #657, #785).
- `validate_workflow` names an unpriced composition's children, and a
  `per_entry` list's index fields no longer make its estimate unknown
  (#655, #772).

**Security**

- Media and remote-encoder requests from a workflow are dialed at the
  address the host policy checked (DNS rebinding closed), every redirect is
  re-validated, a POST follows the same path as a GET, and the HuggingFace
  token is dropped on a redirect that leaves the host or downgrades to
  http (#683, #686, #690).
- Untrusted (the default), a URL whose host does not resolve or is
  percent-encoded is refused at validation rather than left to the fetch;
  `--trust-workflows` keeps the old behaviour. A `file://` URL is refused as
  a media location at validate and at the loader (#618).
- A fetched body is capped at 1 GiB and a fetch at 10 minutes end to end;
  a chunked upload is counted as it streams (#689). Use `upload_asset` for
  larger media.
- No response carries the server's absolute paths: job warnings, log lines
  and phase details name an input by its `asset:` or `output:` reference,
  `get_job` no longer returns a history row's `spec`, and the validate
  plan's `output_dir` is gone - `plan.workspace` names the same place.

**Fixes**

- Chains: seams record their trim and realized crossfade, a saved
  segment-backed video hands downstream its frames, a bare string for chain
  prompts is refused, and the segment label clears on a failed run (#651,
  #653, #660, #662, #667).
- Shots: a `for_each` member's inner shot names are qualified, a cut inside
  a shot drops the seam attributes that opened it, and a join that saves
  nothing still names its shots (#670, #674, #680).
- Audio: a shot consumed by `match_levels` draws no headroom warning,
  `resample_waveform` returns exactly the rounded count, `video_frames`
  keeps the source fps, and the music-video soundtrack is built from the
  song pieces under each cut (#671, #673, #716, #788).
- uint8 frames are no longer colour-inverted by `export_to_video` (#679);
  `get_job_workflow` folds recorded arguments on an unrealized job (#647);
  lazy diffusers type resolution is serialized across threads (#787).

**Plugin**

- `kandinsky-6` skill; `minimax-h3` gains `references/dialogue.md`, the
  guides and music-video render rules; `series-episodes` takes an optional
  look step (palette, `apply_lut`, `film_grain`) (#637, #642, #665, #762).

### 0.9.0

<!-- Drafted from v0.8.0..dd74e17b (develop). Paste into the GitHub release body once the tag has published: gh release edit v0.9.0 --notes-file ... -->

A smaller range than 0.8.0: the LoRA catalog grows to cover three more
bases, the cost planner is corrected for list-driven and `for_each` steps,
and `export_job` reports its zip's real auth gating. No upgrade-order
changes.

**LoRA catalog** (docs/LORAS.md)

- 11 LTX-2.5 entries added: IC-LoRAs for alpha generation, clean plate,
  colorization, day-to-night, layout-to-render, detail refinement,
  restoration, SDR-to-HDR and water simulation, plus cinemagraph and
  slow-motion control.
- MiniMax-H3 goes to 13 trial and 3 rejected entries beyond the 0.8.0 set:
  styles, speech, orbits, action and motion, and a diffusers-native 4-step
  turbo. FastVideo FastH3 (`.diff` keys), RAVEN (unrecognised prefix, loads
  nothing silently) and TaoMate (lowercase `lora_a`/`lora_b`) are rejected.
- New bases: Qwen-Image-2.1 (10 trial, including three few-step distills
  that need their scheduler and sigma overrides, plus edit LoRAs; Fun-Acc
  rejected) and Z-Image-Turbo (13 trial). The Z-Image entries match
  `Tongyi-MAI/Z-Image-Turbo` only; whether they apply to the SDNQ
  checkpoint is untested.
- Every new entry pins the repo's current sha, and its header was read
  against the installed diffusers converter.

**Cost planning**

- `other_device` figures are re-priced for `for_each` counts and shifted
  list drivers (#589, #590).
- A shifted per-entry field in a list driver resets to unknown, and a
  summed child figure takes the children's basis (#593). A numeric string
  in a list-driver entry compares as its number (#593).
- Measured MPS cost entries for `templates/ltx2/text-to-video` and Music 3
  (#590).

**Fixes**

- `assemble-and-score` threads `sample_rate` into its edit join, and mixed-rate
  shots resampled to a pinned `sample_rate` no longer draw a warning advising
  you to pass it (#594).
- `export_job` reports the zip's real gating: `/exports/*.zip` is ungated
  like `/outputs`, so `auth_required` is false whether or not the server has
  a token. The MCP `next` text and the skills now say to fetch `open_url` and
  unpack into `exports/` to bring a project home (#595, #592).

**Plugin**

- The `ltx-2.5`, `minimax-h3` and `minimax-music3` skills moved
  request-specific detail (the LTX caption spec, H3 checkpoint and LoRA
  combinations and cuts recipes, Music 3 loudness) into `references/`
  beside each `SKILL.md`, which are read when the skill points there. The
  12 KiB cap applies to `SKILL.md` alone; a new test fails on an unlinked
  reference or a dead link.
- The H3 and LTX skills point at `list_loras`.

### 0.8.0

<!-- Drafted from v0.7.0..a9e1e72b (develop). Paste into the GitHub release body once the tag has published: gh release edit v0.8.0 --notes-file ... -->

Most of this range landed on `develop` without PRs, so the auto-generated
notes are close to empty. Most of it is the UI stabilization (gates 0-4)
and the second `dw_mcp` pass; the per-phase detail is in
docs/stabilization/ui/. The rest is the LoRA catalog, the H3 latent
upscaler and two security fixes.

**Upgrade order**

- The MCP tools now call new server routes, so a stdio `dw-mcp` needs a
  `dw.serve` at least as new as itself: upgrade the server first. A mounted
  MCP (`dw.serve --mcp`) is always the same version.
- `loras` is now a reserved workspace name. A workspace already called
  `loras` is no longer listed, and the server logs a warning at start;
  rename its directory.

**Security**

- GHSA-fwg5-jfjg-fxpf: a job error no longer carries absolute server paths.
  A file under the job's asset search path is reported as `asset:<name>`,
  one under its output directory as `output:<name>`, and asset not-found
  messages name the libraries searched by origin (workspace, common,
  examples) instead of by directory. The server log keeps the paths. Still
  open: a traceback's frame lines name the server's source and
  site-packages paths, and `get_job` returns the traceback.
- GHSA-crqf-hw9p-r739: `create_workspace`'s MCP result is `name`,
  `default`, `current` and `next` only; `list_workspaces(detail=true)` is
  the opt-in for folder paths. `POST /api/workspaces` is unchanged.
- `GET /api/loras/recommend` and `recommend_loras`: `hub_error` names the
  exception type, or the HTTP status, never the exception's text, which
  could name the server's HF cache directory. The log keeps the full error.
- UI lockfile bumps for open Dependabot alerts (devalue, dompurify,
  brace-expansion, undici).

**LoRA catalog** (docs/LORAS.md)

- A library of the LoRAs tried on a base model, one JSON file each, marked
  `proven`, `trial` or `rejected` with the evidence. The writable `loras/`
  at the server root is shared by every workspace and is read ahead of the
  shipped read-only one. An entry's `model_name`, `weight_name`, `revision`
  and `scale.default` drop straight into a step's `loras` entry. Base models
  match exactly.
- Shipped entries: 7 for MiniMax-H3 (Realism People and the turbo keyframe
  and reference adapters as proven; Acc-PDD, HyperFlow and FastH3 as
  rejected, because they need loaders dw doesn't have), 4 LTX-2.5 IC-LoRAs
  and 2 for FLUX.
- MCP: `list_loras`, `save_lora`, and the opt-in `recommend_loras`. It is
  the only call that searches the Hugging Face Hub. It returns the catalog's
  entries ranked against the request first, then Hub adapters whose card
  declares that exact base. Nothing is downloaded; a single-weight repo's
  header is read to check its layout. Hub rows are candidates to trial and
  carry warnings (`will_not_load`, `unknown_format`, `gated`, `stale`, ...).
- HTTP: `GET /api/loras`, `GET/PUT/DELETE /api/loras/{name}`,
  `GET /api/loras/recommend`, `GET /api/lora-schema`. One Hub search runs
  at a time per server. A concurrent call gets the catalog rows plus
  `hub_error`, and the query is capped at 200 characters and 4 search
  terms.

**New**

- `upscale_h3_latents` and `decode_h3_latents` take a 960x544 MiniMax-H3
  take to 768p in latent space (#499). This is the build withdrawn before
  0.7.0, relanded with the ComfyUI node's normalization wrapper. Its
  `weight_name` must be a bare file name, and `model_name` must be a Hub
  repo id. docs/WORKFLOW_GUIDE.md has the recipe; the #500 A/B found it
  softer than a native 768p render.
- Server routes the MCP tools now use:
  - `GET /api/gallery/{name}/image` returns an image output or `asset:`
    cropped, fitted to `max_dimension` and halved until it fits `max_bytes`.
  - `max_total_bytes` on `/frames` shrinks every tile to one shared size.
  - `PATCH /api/workflows/{name}` applies a JSON merge patch under the save
    lock. `save_workflow`'s patch mode calls it.
  - `DELETE /api/jobs/{id}/run` deletes a finished job's run directory.
    `delete_output(job_id=)` calls it, and a job still queued or running is
    a 409.
  - `findings` on gallery metadata reports measured level problems
    (`full_scale`, `near_silent`) with the fix.
  - `acknowledge` in a cost 409 is the `{fingerprint, minutes, downloads}`
    to resend.
  - `output_kinds` on a job, and on each `step_end` event, maps each file to
    `image`, `video`, `audio`, `text` or null.
- Every JSON route declares its response model, and the UI's types are
  generated from the server's OpenAPI document.
- `dw-mcp` no longer imports Pillow; images and frame tiles are fitted on
  the server.
- Web UI: dialogs and popovers run on Bits UI, with keyboard help on the
  modal. Every datalist is now a suggestion combobox that keeps typed text.
  The job page renders outputs by the server's media kinds, audio and text
  included.
- Plugin: the `minimax-h3` skill names the 4-step draft and the stacked
  Realism People LoRA, and rules out loader-only LoRAs (#585). `ltx-2.5`
  names the wait reply's `timeout_applied_seconds` and `timeout_capped`
  (#546).

**Fixes**

- Validating a workflow that needs an uncached gated repo (e.g. flux-dev on
  a fresh box) no longer answers 500. A response that fails its model is
  logged and sent rather than 500ing, so a retried `POST /api/jobs` can no
  longer queue a job twice.
- A scheduler parameter defaulting to `-inf` reads `"-inf"`, not null.
- The phase watchdog measures silence from the last event, so it no longer
  reports false stalls.
- The unquantized FLUX templates use sequential offload. Model offload left
  the 22 GiB transformer no room on a 24 GB card (#580).
- `mix_audio`'s rate-mismatch warning no longer advises `sample_rate`,
  which relabels the rate rather than resampling (#586). `find_loop_bed`'s
  `no_loop_bed` names the in-shot rule that actually ruled windows out
  (#587).
- Deleting a job's run twice says the run is already gone.
- MCP: `upload_asset` confines a source to the workspace the call names.
  `get_output_frames`' audio excerpts share the response byte budget. A bad
  `DW_MCP_MAX_WAIT_SECONDS` keeps the default with a warning instead of
  failing the import. The startup probe reads a 401 from the status code.
- UI: workspace, folder and prompt names follow the engine's one
  name-segment rule. The dtype select keeps a dtype it doesn't list. Text
  outputs render as text, and audio and text stay out of workflow card
  proofs (#573).

**For developers**

- UI architecture ratchet over `ui/src`, in CI alongside the engine's.
  Reference prefixes are spelled only in `references.ts`, and the UI's
  copies of engine vocabularies are pinned to their owners.
- The response contract is generated under the FastAPI and Pydantic pinned
  in `constraints-openapi.txt`. Every route `api.ts` calls must declare its
  response model.
- `dw_mcp`'s copied constants are pinned to their engine owners
  (`tests/test_mcp_twins.py`), and every tool that takes
  `acknowledged_cost` is checked to refuse without it.
- CI runs the e2e suite before `develop` moves, once per push while the
  release PR is open.

### 0.7.0

- A sub-workflow path is resolved by one function (`library.resolve_sub_workflow_reference`) at every site, so a path a run can open is one validation, the realized workflow's digest and the observed-cost lookup can open too.
  - `builtin:builtin:x.json` no longer loads `x.json`: only the leading prefix is stripped, so the name `builtin:x.json` is looked up and reported as `SubWorkflowNotFound`.
  - At run time a missing `builtin:` workflow now raises `SubWorkflowNotFound` (naming the packaged root) instead of `validate_workflow_path`'s missing-file error.
  - The realized workflow's sub-workflow digest and a composed child's observed cost now fall back to the same catalog root, so a catalog sub-workflow a run could open is also digested and costed.
- A run that fails before it opens its run directory no longer rewrites the previous run's `manifest.json` when the same workflow instance is reused: `Workflow.run` resets the directory and version it carried.
- The per-variant lines of a kernels "Cannot find a build variant" error are sorted by dw (`kernel_availability.stable_message`), so the message no longer varies by process.
- The `argument_template` schema description now says what the code does: handed arguments are held on the child at run time, never written into the definition, and an authored value is the fallback.
- `gain_audio` rounds a frame-addressed region's end once, as `slice_audio` does, so a region's end can no longer be one sample off the matching slice's.
- `concat_videos` refuses a track with no sample rate (`concat_videos: '<name>' has audio with no sample rate`) instead of joining it unresampled at the wrong speed and pitch; `dissolve_videos` gives the same message in place of the resample error. Save that step with `audio_sample_rate` in its result and join the saved file through an `output:` reference. An unpinned `dissolve_videos` with such a track now raises this `ValueError` rather than a `TypeError`.
- For developers (Python paths only; nothing on the API or MCP reaches them):
  - `Workflow`'s one-line check methods are gone: `validation_context`, `sub_workflow_warnings`, `adapter_warnings`, `inherited_vram_warnings`, `slice_past_end_warnings`, `shot_span_warnings`, `null_variable_argument_warnings` and `cache_hits`. Call `validation.workflow_context(workflow, ...)`, `validation.run_warning_check(workflow, "<name>", ...)` and `workflow_run.cache_hits(workflow, arguments)`.
  - Reference prefixes (`variable:`, `asset:`, `output:`, ...) are read and built only through `dw.references`; a hand-written prefix check elsewhere fails the `prefix_handling` ratchet.
  - `scripts/arch_metrics.py --check docs/stabilization/baseline.json` runs in CI and `scripts/preflight.sh`, so a PR that raises any architecture metric goes red. The module-size metric is `modules_over_size_ceiling` (fail over 1,100 lines, warn over 1,000), renamed from `modules_over_1000_lines`.
  - Agent context: CLAUDE.md files went from 957 to 129 lines; `docs/ARCHITECTURE.md` is the seam map (concept, owning module, rule, enforced-by).
- The stabilization freeze is lifted (`stabilization-gate-4`).

### 0.6.0

<!-- Drafted by the release agent, model claude-opus-5-5 via the anthropic provider, from v0.5.0..54f8a3c9 (stabilization/gate-3). -->

This range landed on `develop` without PRs, so the auto-generated notes are
close to empty. Most of it is the architecture stabilization (2026-09-28 to
2026-10-01); the per-stage detail is in docs/stabilization/ROADMAP.md. Paste
this section into the GitHub release body once the tag has published (`gh
release edit v0.6.0 --notes-file ...`).

**Breaking and behaviour changes**

- The three library listings (`GET /api/workflows`, `/api/prompts`,
  `/api/assets`) share one envelope. Removed: `workflow_dir`, `prompt_dir`,
  `asset_dir`, `sources` (workflows), `prompt_dirs`, `asset_dirs` and
  `origins` (prompts). The writable root is now the `libraries` entry with
  `writable: true` and `origin: "workspace"`. Renamed: assets
  `libraries[].dir` is `root`, and the MCP compact workflow listing's
  `sources` is `libraries`. Added to all three: `libraries: [{origin, root,
  writable}]` in search order, `shadowed: [{name, origin, shadowed_by}]`, and
  `origin`/`writable` on every entry. Item keys, `details`, `folders`, sort
  order and the single-item reads are unchanged.
- The `teacache` pipeline `configuration` key is removed. A workflow that
  sets it fails validation (`'teacache' was unexpected`). Use `cache`
  (`first_block`, `mag`, `taylorseer`; docs/ACCELERATION.md). The guide's
  "TeaCache" sections are gone, so `get_guide(section="TeaCache")` no longer
  resolves.
- `POST /api/jobs`, `POST /api/jobs/{id}/rerun` and a workflow save whose
  validation itself crashes answer **500** `internal error - the server log
  has the detail` when something fails after the request was admitted. They
  used to answer 400 for any exception. A refused request is still 400. A
  crashing validation check is one `check '<name>' failed (<ExcType>) - the
  server log has the detail` finding and every other check still reports; a
  crashing warning check is a warning and never refuses. A null-path error no
  longer starts with `None: `.
- The REPL is removed (`dw-repl`, `python -m dw.repl`; the guide is now
  docs/WORKER_GUIDE.md). `python -m dw.run` is an HTTP client of a running
  `dw.serve` and takes `--server`, `--workspace` (a server workspace name, no
  longer a directory) and `--token`. `-o/--output_dir`, `--prompt-dir`,
  `--asset-dir`, `--output-layout`, `--trust-workflows` and `-l/--log_level`
  are gone; set them on `dw.serve`. `httpx` is a base dependency.
- `save_workflow`, `save_prompt`, `upload_asset` and `keep_output` no longer
  return the server's absolute path. They return the name, workspace, origin
  and `reference` (#527).
- A job runs the definition admission checked. Editing or deleting the file
  while the job waits does not change it; a rerun admits the file afresh. An
  asset, output, prompt or sub-workflow that changes or disappears while a
  job waits now fails at the step that reads it, not at job start.
- A rerun rechecks its `asset:`/`prompt:`/`output:` references and answers
  400 when one no longer resolves. Admission refuses an `asset:` whose
  workspace copy is a symlink out of the library.
- Upload, keep and delete with no asset library all answer 409 `This
  workspace has no asset library`; upload used to write into `outputs`.
  Deleting a read-only library entry is one 403 message for all three
  libraries.
- In a named workspace, `prompt:` resolves against the server's prompt
  library everywhere, including plan building; creating a workspace no
  longer makes an empty `prompts/`. `prompt:name.json` now resolves.
- More is caught at validate: a `vram_estimate` is checked even when the
  workflow has no `cost` block (#552), and only against the pipeline it was
  measured for (#516); a `{"location": ...}` media entry is size-checked and
  probed like a plain path (#518), so a too-short `dissolve_videos` input is
  refused; a literal numeric `sample_rate` on `slice_audio` is honoured as a
  relabel; a literal `null` `threshold` or `index` on `select` is refused;
  `audio_bleed_ms` with only one input warns (#565).
- `get_output_frames` refuses `names` or `boundaries` without `seams`. They
  used to be dropped silently (#554).
- `concat_videos` fills a silent input with silence for its length instead
  of shifting later shots' audio early (#553), and fits each input's audio
  to its own frame count, warning `audio_frame_drift` for one that runs long
  (#562). A step's declared `result.fps` is handed on to later steps, and
  `join_into_song` refuses a contradicting `fps` (#513). A frame-addressed
  `slice_audio` end is rounded once, which can move it by a sample (#557).
- A composed `for_each` member whose parent saves the result now gets its
  template's fps and audio fit. LTX-2.5 image-to-video members were written
  at 8 fps (#561).
- Embedded image metadata no longer carries a `generator` string, keeps
  `loras` and `ip_adapter` (so "open as workflow" works for adapter steps),
  and a composed child's steps no longer carry `argument_template`.
- After upgrading: every plan fingerprint changes once, so a bound
  acknowledgement made before the deploy gets one 409. `base-and-refiner`,
  `ltx2/generative-upscale`, `ltx2/refine-clip` and `ltx2/two-stage` miss
  the step cache once.

**New**

- `templates/ltx2/upscale-clip`: generative 2x upscale of the caller's clip,
  with its soundtrack paired back on (#548). `templates/ltx2/refine-clip`:
  2x latent refine of the caller's clip, about 2.9 min cold on an RTX 3090;
  the source is trimmed to `num_frames` first (#549).
- The `join_into_song` task joins dialogue shots into a song, placing the
  song from the measured dialogue length at run time (#513). The
  `minimax-h3` skill and the workflows guide carry the recipe (#514).
- The `find_loop_bed` task ranks room-tone loop windows as they sound
  looped (near-programme material, lap-rate modulation, ticks). It is
  shot-aware: no candidate crosses a shot boundary. `shot_dead_air`, the
  `minimax-h3` and `series-episodes` skills point at it (#544/#545).
- `keep_output` records the source job, run, version and workspace, so
  `get_gallery_metadata` on a kept asset reports its job (#556).
- A composed sub-workflow's manifest entries carry `parent_step` (#560).
- `pair_audio` warns `shot_position_regridded` when it moves a measured
  shot start by 5 ms or more (#563), and loads a string `video` path.
- A job records the full warning set `/api/validate` reports, and
  validate's argument-error 400 carries warnings. `workflow.json` records
  the folded variables: realized constants, resolved list entries and
  snapped values.
- `get_job_workflow` and the job export answer with the admitted
  definition when the workflow file has since moved or stopped parsing.
- `dw.run` prints a job's whole event tail and its warnings, exits 130 on
  Ctrl-C before a job id, and reports a timeout as one error line.
- A fully cached rerun no longer loads released pipelines: `ltx2/two-stage`
  with the same seed went from 78.8 s to 0.77 s on an RTX 3090.
- Clearer error text: the `image_crf` error names the video passed where an
  image was expected (#511); an image task given a video, and a join size
  mismatch, name the route through `video_frames` and `resize_rescale`
  (#550/#551); the frame-size error names every mismatched video by its
  index; `dissolve_videos` names every too-short input in one error.
  Audio shaping steps log seam fades, score offset and fade-out (#564), and
  `audio_bleed` logs each bled seam (#566).
- The plugin skills tell an agent to pass `plan.estimate` plus a margin as
  `wait_for_job`'s `timeout_seconds` (#546).

**Fixes**

- Validation and `workflow.json` see constraint-snapped values.
- Sub-workflow warnings are strings at the author's step and use the
  caller's arguments; the web UI showed `[object Object]`.
- Validation, submit and the worker check `asset:` references against the
  job's own workspace, not the default one.
- A run's directory and version are claimed atomically under a lock in
  dw's settings directory, so two runs of one workflow cannot share a
  number, and a gallery delete no longer races an opening run.
- A `prompt:` name that climbs out of the prompt library is refused without
  probing the disk outside it. A missing file there used to be reported as
  not found.
- `manifest.json` is written atomically, so a killed worker leaves the
  previous manifest (#517).
- Step cache: a step that borrows a pipeline (`pipeline_reference`,
  `reused_components`) misses when anything up its borrow chain changes, and
  a stale resident pipeline is no longer reused.
- Whisper `transcribe_audio` no longer truncates a multi-line clip in
  plain-text mode (#559).
- `mix_audio`'s dB-typo warning ignores non-integer gains such as
  `find_loop_bed`'s (#555).
- The shot-name collision warning drops its doubled step prefix and no
  longer repeats on `pair_audio`/`interpolate_frames` (#568).
- Detail-cache pruning is safe under concurrent requests; a warning helper
  that raises never refuses a job; `model_name` refusals use one wording
  (#529).

**Internal (for developers using dw as a Python library)**

None of this reaches the HTTP API or MCP.

- Import cycles are gone, no module is over 1,000 lines and no function over
  150. Reference prefixes are spelled only in `dw/references.py`.
- `dw.workflow_sources` is `dw.library` (`WorkflowSource` is `LibraryRoot`,
  plus `LibraryPath`).
- `dw.loudness`, `dw.media_audio`, `dw.media_info` and `dw.teacache` are
  gone; their contents are in `dw.dsp` and `dw.media`. `normalize_audio` and
  the other dynamics tasks are in `dw.tasks.audio_dynamics`, the join
  helpers in `dw.tasks.joins`.
- `result.py` split into `dw.writers`, `dw.audio_qc` and
  `dw.output_extraction`. `pipeline_processors/pipeline.py` split into
  `placement`, `components`, `adapters` and `progress`. `Workflow.run`'s
  phases are in `dw.workflow_run`, pipeline ownership in
  `dw.pipeline_ownership`, validation in `dw.validation` (which absorbed
  `dw.result_fps`, `dw.null_media` and `dw.select_validation`), the trust
  gate in `dw.trust`.
- `pipeline_cache_key` and `step_pipeline_keys` are in `dw.step_cache`;
  `dw.plan` no longer re-exports `unseeded_cache_warnings`.
- `create_app` is a factory over `dw/server/routes/*`, and
  `app.dependency_overrides` does not reach their routes. Worker messages
  are typed in `dw/worker_protocol.py` (`probe_id` is `request_id`;
  `ping`/`pong` removed). MCP tools are in `dw_mcp/tools_*.py`.
- An object passed to `Workflow.run` is the object the steps use, so an
  in-place write is visible to the caller. A composed child no longer
  deep-copies its handed arguments.

### 0.5.0

<!-- Drafted by the release agent, model claude-opus-5-5 via the anthropic provider, from v0.4.0..f272188 (origin/develop). -->

Most of this range landed on `develop` without PRs, so the auto-generated
notes name only the Mac PR (#470) and a deploy-script PR (#476). Paste this
section into the GitHub release body once the tag has published (`gh release
edit v0.5.0 --notes-file ...`).

**Breaking and behaviour changes**

- `templates/ltx2/two-stage` no longer has `full_width`/`full_height`. They
  never changed the output, which is always exactly 2x `width`/`height`. A
  call that still passes them is refused as an unknown variable (#506).
- Every LTX-2.5 template refuses a `width` or `height` that isn't a multiple
  of 32 at validate and at `run_workflow`, before the pipeline loads (#505).
- The MiniMax-H3 Ref2VA VRAM ceiling is now projected per step, after
  `for_each` expansion, and adds 1 GB for each non-null reference. At
  1344x768 on a 24 GB card the limits are 243/209/175/141 frames with 1/2/3/4
  references. Calls that used to pass are now refused, for example 209
  frames with 3 references. A `for_each` refusal names the member
  (`Member 'shot@...'`). Eight more Ref2VA templates declare the ceiling
  (#479/#501).
- A workflow with no `vram_estimate` gets a `vram_projection_inherited`
  warning, not a refusal, when the catalog template that loads the same
  pipeline would be over its ceiling (#502).
- The VRAM ceiling is checked against the serving device's own cost entries
  (or its measured capacity), not every CUDA card in the catalog. A 64 GB
  Mac is no longer refused against the RTX 3090 entry (#470).
- `asset:`, `prompt:` and `output:` references written directly into a step
  are resolved at validate and at submission. A stored workflow with a
  literal reference to a missing file now fails validation (#494).
- `validate_workflow` refuses a `for_each` item's reference that resolves to
  null, which the run already refused (#478). It also refuses a frame-size
  mismatch between the `asset:`/`output:`/path inputs of `concat_videos` and
  `dissolve_videos` (#504).
- A `transcribe_audio` step with `timestamps` must set `content_type:
  application/json` (#498).
- A `weight_name` (a LoRA's, an IP adapter's) must be a relative file inside
  the model repo. An absolute path, a backslash, a drive or a `.`/`..`
  segment is refused at validate. Media path and glob refusals no longer
  list the server's directories.
- `previous_result:<step>.<key>` for a key that no result carries is an
  error. It used to run zero iterations and save nothing.
- `templates/minimax/video-with-audio-768p` runs its turbo LoRA at its
  trained strength. It had been running at 16x, so its output changes (#468).
- On macOS, parallel checkpoint loading is off by default, and so is SDNQ
  quantized matmul on MPS. Group-offload CUDA streams are dropped, with a
  warning, when the onload device isn't CUDA or XPU. An explicit
  `HF_ENABLE_PARALLEL_LOADING` still wins (#470).
- A `for_each` whose members produce the same shot name now warns
  `shot_name_collision` (#508). `assess_output` has a new `shot_dead_air`
  finding for silent gaps inside a shot, and `concat_videos` marks its joins
  as hard cuts, so `seam_frame_jump` no longer fires on a deliberate cut
  (#465/#466).

**New**

- Apple Silicon (MPS): the CUDA templates, LTX-2.5 and `minimax/music`
  included, run unchanged. Memory figures and the chip name are real, and
  torch's CPU-fallback warning is shown (#470).
- The `attribute_voices` task names which reference voice sings or speaks
  each line or window, by timbre. It uses demucs separation and ECAPA
  embeddings, and `demucs` is now a dependency. `list_tasks` marks the
  read-only probes with an `assessment` flag (#485/#494). The
  `minimax-music3` skill points to it for multi-singer songs (#495).
- `normalize_audio(limit=true)`: a true-peak look-ahead limiter that reaches
  `target_lufs` past a loud transient. It warns `limiter_heavy` past 6 dB of
  reduction and `target_lufs_capped` (`limited: true`) past 12 dB
  (#474/#496).
- `assemble-and-score` takes `target_lufs` (#467) and `limit` (#497, still
  open). The `series-episodes` skill says to match episodes downward to one
  series target. **Unfinished (#497):** with `limit: true` the mix holds
  -3 dBTP, but the AAC-muxed film can land up to about 1 dB above it.
- `transcribe_audio(timestamps="segment"|"word")` returns `{text, chunks}`.
  Unset, it still returns plain text (#483).
- `templates/ltx2/extend-clip` takes a `clip` to extend an existing clip.
  The opening isn't generated when one is given (#446).
- `save_workflow`, `delete_workflow`, `upload_asset`, `delete_asset` and
  `list_assets` take `workspace=` for one call. Their replies name the
  workspace they acted on (#463).
- A LoRA with `model_name: null` is switched off and warns `lora_disabled`.
  It used to validate clean and then fail after the model load (#469).
- `get_guide(section=...)` reaches a `###` subsection and returns its
  `parent_section` (#503).
- `upload_asset`'s refusals give a working `curl` to `POST /api/uploads`
  and state the 200 MB limit. The guide explains that `for_each`
  item-level `from_previous_result` must name the member, as
  `slice@<entry>` (#481/#482).
- A running job's `manifest.json` is rewritten after each step, so finished
  `for_each` members show up before the run ends (#480).
- `SECURITY.md`: report vulnerabilities privately, not as issues.

**Fixes**

- `templates/ltx2/extend-clip` frees the opening's pipeline before the
  extension loads, so it no longer holds two LTX-2.5 stacks on the GPU
  (#523).
- `concat_videos`/`dissolve_videos` load a `{"location": ...}` entry in
  `videos` (#510).
- A modular step whose outputs include latents no longer crashes at save
  (#507). `pair_audio` unwraps a pipeline's batch of one video.
- `transcribe_audio` works on clips over 30 s, and a non-Whisper model on a
  long clip still returns text.
- `segment` works again: the SAM2 `KeyError` is fixed, and the
  GroundingDINO query is written the way it scores. Dead default input URLs
  in several templates are replaced (#470).
- `upload_asset(file_path=...)` accepts the writable shared asset library
  (#448).
- `host_memory_job_peak_rss_mb` is a running max (#457).
- `dw.serve` exits on SIGTERM with an MCP client still connected (#477).
- The `shot_dead_air` finding names the room-tone remedy. The
  `normalize_audio` warning no longer says that gaining down always succeeds
  (#491/#492). The docs describe `dead_air_floor_dbfs` correctly (#519).
- The `minimax-h3` skill carries the 24-shot field report's prompting rules
  (#484).

### 0.4.0

The auto-generated notes for this range are a single merge line, since the
work landed on `develop` without PRs. Paste this section into the GitHub
release body once the tag has published (`gh release edit v0.4.0
--notes-file ...`).

**Breaking and behaviour changes**

- `download_output` over a `dw.serve --mcp` endpoint refuses a call with no
  `destination`. It used to write into the server's own directory (#353).
- Untrusted workflows are refused in more cases (#409-#413):
  - a `*_type` that doesn't resolve to a class, or that isn't a kind a
    workflow constructs: a diffusers or transformers model, pipeline,
    scheduler, tokenizer or processor, a quantization config, an auto
    factory, a diffusers reference/condition type or an attention processor.
    A plain `torch` class such as `torch.nn.Linear` is now refused;
  - `constant:` walks through `_` names or out of the allowed packages;
  - URLs with backslashes;
  - `text/html` and `text/xml` result types;
  - media hosts that aren't globally routable, including 100.64/10 (CGNAT,
    and so Tailscale);
  - more than 5 redirects;
  - images over 50M pixels.

  Listings and export zips drop symlinks that escape their root.
  `--trust-workflows` lifts all of these.
- `run_workflow` validates the caller's `arguments` when it queues the job
  (#414/#415). `validate_workflow(arguments={})` checks a run with no values
  supplied, not just the document (#364).
- A fractional value for an int variable is refused (#338), and so is a
  still image passed as a video argument (#347).
- `templates/minimax/music` normalizes to -3 dBFS instead of -1, so its output
  is quieter (#362).
- Every response carries `X-Content-Type-Options: nosniff` and
  `X-Frame-Options: DENY`. Active document types under `/outputs` and
  `/inputs` are served with `Content-Security-Policy: sandbox`.
- A validate-time probe reads only a literal media path that the run itself
  would be allowed to read.
- A dict or list passed to a string-typed variable is refused (#433).
  `templates/ltx2/keyframes` takes `first_image`/`last_image` as plain
  strings, not `{"location": ...}` (#431/#433).
- `loop_frames` returns float32 frames in [0, 1] instead of uint8, the shape
  `LTX2ReferenceCondition` needs; a keyframe condition still wants
  `frames_as_array`. `ltx2/reference-sheet`'s default asset is now
  `asset:reference_sheet.jpg` (#444).
- `validate_workflow` refuses a `components` name the pipeline doesn't
  register; `duration_head` is gone from the in-context LTX-2 templates
  (#442).
- A `{"media_type": "image"}` reference on a video argument loads as a
  one-frame still (#443).
- `pair_audio fit: "video"` always fits, and warns on any nonzero gap
  (#428/#429). `concat_videos` and `dissolve_videos` pad a short joined
  track to the frame grid, warning (`joined_audio_padded_to_frames`) only
  when the pad is a frame or more; a residual the AAC mux trims off is
  logged, or warned as `joined_audio_short_after_mux` from a frame up.
  `media.shots` is measured against the file as written (#426/#435/#454).
  Neither warns about resampling inputs that agree to a pinned
  `sample_rate` (#453).
- New warnings: `match_levels_near_silent` (#434), and `shot_span_overrun`
  from the probes plus a validate-time check (#425).
- Error text changed: `delete_workspace` (#437/#438), the sub-workflow path
  refusal names the places it looked (#422), and `/outputs/asset:...` misses
  name the asset without server paths.

**New**

- The `assess_output` tool and `GET /api/gallery/{name}/assess`, plus the
  probe tasks `analyze_shots`, `analyze_seams` and `analyze_sync_drift`
  (#387/#388).
- A joined video records its shot boundaries (`media.shots`).
  `get_output_frames(seams=true)` uses them, so it no longer needs
  `boundaries` (#385).
- Run versions (`v<N>`):
  - `list_gallery` returns `run_id`/`version` and filters by `folder` and
    `version`;
  - `output:<wf>/v<N>/<file>` references;
  - `wait_for_job` returns `run_version`;
  - export zips download as `<wf>-vN-<job>.zip`.
- `list_gallery(media=true)` adds durations, and `output:` names work in
  gallery reads (#356).
- `DW_PUBLIC_URL` adds absolute URLs to gallery and export responses.
  `export_job` also returns `auth_required` and `open_url` (#353).
- A `grade` task for images and video: exposure, contrast, saturation and
  temperature/tint (#349).
- The `templates/minimax/shots-batch` H3 template (#352).
- Every generative template takes a `seed` argument (#351).
- `normalize_audio(target_lufs)`, and `integrated_lufs` plus true peak in
  media metadata (#361).
- `gain_audio` with no region gains the whole track (#395).
- `world_fade_out_ms` on `assemble-and-score` (#339).
- Download progress shows in `phase_detail` (#343). `phase_stall` events
  now read as informational (#357).
- `workflow`, `inline_workflow` and `prompt` also accept a JSON string. A
  mistyped workflow name gets suggestions from the catalog (#397).
- Host caches are released when each job ends (#368), and the skills point
  at `clear_memory`.
- `get_job_events(kinds=...)` and `?kinds=` on the event-log route; a kind
  matches an event's `event` or its `kind`, so `["phase_stall"]` selects
  one warning type (#436).
- `get_memory` reports the step cache's `entries` and `retained_bytes`
  (#418).
- `get_output_image` and `/outputs` resolve `asset:` references (#445), and
  `get_output_frames(seams=true)` works on linked assets (#430).
- Compact `assess_output` lists each finding once (#427). Shots are named by
  their source when joined inputs already carry shots (#432).
- A task-only workflow's run history counts, so its estimate can quote
  `basis: observed` (#439). The Music 3 hint no longer shows on video
  (#441).

**Fixes**

- The step cache's retained-byte count no longer only grows (#418).
- `templates/ltx2/keyframes` (#431), `restore-decompression` (#442) and
  `reference-sheet` (#444) run with their own defaults again.
- Joined audio and shot maps stay on the frame grid through repeated joins
  (#423, #426, #428, #435).
