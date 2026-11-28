#!/usr/bin/env bash
# Runs the test suite under macOS `leaks` (ER-2). Uses the release build: leaks
# does not work on ASan-instrumented binaries.
#
# Death tests are skipped: they fork a child that must abort, and under `leaks --atExit`
# that child is left stopped, so the run hangs forever. ASan covers those paths in the
# debug build. A --gtest_filter passed to this script overrides the default (last wins).
set -euo pipefail
cd "$(dirname "$0")/.."
cmake --preset release >/dev/null
cmake --build --preset release --target bibbity_tests
MallocStackLogging=1 leaks --atExit -- ./build/release/bibbity_tests \
    --gtest_filter='-*DeathTest*' "$@"
