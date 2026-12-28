#!/usr/bin/env bash
# Build a distributable wheel: the SPA is built with npm and copied into the
# dw.server package (where default_ui_dir finds it in an install), the guides
# dw.server serves are copied into dw/docs/, the example catalog into
# dw/examples/, the plugin's skills into dw/skills/, and the wheel is assembled
# around them.
set -euo pipefail
cd "$(dirname "$0")/.."

(cd ui && npm run build)

rm -rf dw/server/ui
cp -r ui/dist dw/server/ui
# The licence of what the built UI carries copies of: the Geist fonts and the
# shadcn-svelte components (docs/ATTRIBUTIONS.md)
mkdir -p dw/server/ui/licenses
cp ui/node_modules/@fontsource-variable/geist/LICENSE dw/server/ui/licenses/geist-OFL.txt
cp ui/src/lib/kit/LICENSE.md dw/server/ui/licenses/shadcn-svelte-MIT.md

# The guides dw.server serves at /api/guides. A checkout reads the repo's
# docs/ directly (dw/server/guides.py prefers it), so this copy only matters
# to an install - but without it an installed server has no guides at all.
# Every doc goes in: read_guide only ever opens the names in
# dw.server.guides.GUIDES, so the extras are inert.
rm -rf dw/docs
mkdir -p dw/docs
cp docs/*.md dw/docs/

# The example catalog an installed server offers beside the workspace's own
# (dw/serve.py packaged_examples_dir), as the Docker image carries it in
# /opt/dw/examples. A checkout serves its own workflows/ regardless. Only
# tracked files go in: workflows/*/assets/ holds generated media (gitignored).
rm -rf dw/examples
mkdir -p dw/examples
# A checkout copies what git tracks. The Docker build has no .git and no git
# (docker/Dockerfile's wheel stage), and its context is already a clean tree
# (.dockerignore), so there every file under the three folders is copied,
# bar the generated media git ignores (workflows/*/assets/)
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    list_examples() { git ls-files -z -- workflows prompts loras; }
else
    list_examples() {
        find workflows prompts loras -type f \
            -not -path 'workflows/*/assets/*' -print0
    }
fi
list_examples | while IFS= read -r -d '' f; do
    mkdir -p "dw/examples/$(dirname "$f")"
    cp "$f" "dw/examples/$f"
done

# The skills `dw setup` links into ~/.agents/skills for clients without the
# plugin (dw/setup_skills.py). A checkout links plugins/dw/skills itself.
rm -rf dw/skills
cp -r plugins/dw/skills dw/skills

python -m pip show build >/dev/null 2>&1 || python -m pip install build
python -m build

echo ""
echo "Artifacts in dist/. dw/server/ui/, dw/docs/, dw/examples/ and dw/skills/"
echo "are build products (gitignored); remove or rebuild them - a checkout serves ui/dist,"
echo "the repo's own docs/ and its own workflows/ regardless."
