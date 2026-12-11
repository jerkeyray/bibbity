#!/usr/bin/env bash
# The full local check: every preset, every golden prompt, leaks. Golden tests may not skip
# here: a missing model/ or golden/ is a failure (BIBBITY_REQUIRE_GOLDEN=1), so a broken
# local setup can't pass silently. Plain `cmake --workflow` skips them instead, so a clean
# clone without the model still builds and tests green.
#
#   scripts/check_all.sh            # lint, debug + tsan (short golden), release (all golden), leaks
set -euo pipefail
cd "$(dirname "$0")/.."

export BIBBITY_REQUIRE_GOLDEN=1

echo "== lint"
scripts/lint.sh

echo "== debug (ASan + UBSan)"
cmake --workflow --preset debug

echo "== tsan"
cmake --workflow --preset tsan

echo "== release, all golden prompts"
BIBBITY_GOLDEN_ALL=1 BIBBITY_GOLDEN_4K=1 cmake --workflow --preset release

echo "== leaks"
scripts/leaks.sh

echo "== all checks passed"
