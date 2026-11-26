#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
patch_file="$PWD/compat/lean-fp-analysis-v4.35.patch"
dependency=.lake/packages/LeanFpAnalysis
expected_revision=2319c11960af835ae01ca4d16a2c0ef7e0408068

# Materialize the pinned Lake dependencies before applying the compatibility patch.
lake env true
if [[ $(git -C "$dependency" rev-parse HEAD) != "$expected_revision" ]]; then
    echo "Expected LeanFpAnalysis at $expected_revision." >&2
    exit 1
fi

if git -C "$dependency" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "LeanFpAnalysis compatibility patch already applied."
else
    git -C "$dependency" apply "$patch_file"
    echo "Applied LeanFpAnalysis compatibility patch."
fi
