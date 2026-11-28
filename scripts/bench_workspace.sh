#!/usr/bin/env bash
# The `bench` workspace of a host that runs the mps H3-Image bench (mini-ai).
# What it must hold is in bench/README.md, "Bench workspace on mini-ai".
#   scripts/bench_workspace.sh {sync|check} [workspace]
# Default workspace: ~/diffusers-workspace/bench.
# sync  copies this checkout's bench/workflows/h3-image-mps-*.json into
#       <ws>/workflows/bench/ and creates <ws>/outputs/.
# check reports what is missing or differs, and exits 1 if anything does.
# Neither deletes anything, and neither writes to the int8 folders.
set -euo pipefail

SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../bench/workflows" && pwd)"
INT8="assets/h3-prequantized-int8"

problems=0
problem() { echo "$1" >&2; problems=$((problems + 1)); }

cmd_sync() {
    local ws="$1" file target
    if [ -L "$ws" ]; then
        echo "$ws is a symlink: a workspace root must be a real directory" >&2
        return 1
    fi
    mkdir -p "$ws/workflows/bench" "$ws/outputs"
    for file in "$SOURCE"/h3-image-mps-*.json; do
        target="$ws/workflows/bench/$(basename "$file")"
        if [ -L "$target" ]; then
            echo "$target is a symlink: not writing through it" >&2
            return 1
        fi
        cp -- "$file" "$target"
        echo "copied $target"
    done
}

cmd_check() {
    local ws="$1" part file target
    [ -L "$ws" ] && problem "$ws is a symlink: a workspace root must be a real directory"
    [ -d "$ws" ] || problem "$ws is missing"
    [ -d "$ws/outputs" ] || problem "$ws/outputs is missing"
    for part in text_encoder transformer; do
        # every sdnq folder carries this file, so an empty one does not pass
        [ -f "$ws/$INT8/$part/quantization_config.json" ] ||
            problem "$ws/$INT8/$part is missing or incomplete"
    done
    for file in "$SOURCE"/h3-image-mps-*.json; do
        target="$ws/workflows/bench/$(basename "$file")"
        if [ ! -f "$target" ]; then
            problem "$target is missing"
        elif ! cmp -s -- "$file" "$target"; then
            problem "$target differs from $file"
        fi
    done
    if [ "$problems" -gt 0 ]; then
        echo "$ws: $problems problem(s); see bench/README.md" >&2
        return 1
    fi
    echo "$ws: ok"
}

main() {
    local ws="${2:-$HOME/diffusers-workspace/bench}"
    # `[ -L link/ ]` is false: drop trailing slashes before asking
    while [ "${ws%/}" != "$ws" ] && [ "$ws" != "/" ]; do ws="${ws%/}"; done
    case "${1:-}" in
        sync) cmd_sync "$ws" ;;
        check) cmd_check "$ws" ;;
        *) echo "usage: $0 {sync|check} [workspace]" >&2; exit 2 ;;
    esac
}

main "$@"
