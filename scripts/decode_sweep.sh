#!/usr/bin/env bash
# Decode speed across pool settings, measured so that heat doesn't pick the winner.
#
#   scripts/decode_sweep.sh <reps> <rest_s> "<env> ..." "<env> ..." ...
#   scripts/decode_sweep.sh 3 20 "BIBBITY_THREADS=10" "BIBBITY_THREADS=4"
#
# Each argument after the first two is one configuration: environment assignments for
# `bibbity profile-decode`. Repetitions are interleaved (A B C, A B C, ...) with a rest before
# each run, so a machine that warms up over the sweep slows every configuration alike instead
# of whichever ran last. Prints one line per run and a median per configuration.
# Use an odd repetition count so the median is a real run.
# Run plugged in; the script wraps itself in caffeinate.
set -euo pipefail
set -f  # Split settings into words without expanding filename patterns.
cd "$(dirname "$0")/.."

if [[ $# -lt 3 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    echo 'usage: decode_sweep.sh <positive reps> <rest_s> "<env> ..." ...' >&2
    exit 2
fi
reps=$1
rest=$2
shift 2
bin=./build/release/bibbity
model=models/Qwen3.5-0.8B
extra=${SWEEP_ARGS:---steps 128}
if [[ " $extra " == *" --seconds "* ]]; then
    echo 'decode_sweep requires per-step metrics. Use --steps instead of --seconds.' >&2
    exit 2
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

for ((r = 1; r <= reps; r++)); do
    i=0
    for cfg in "$@"; do
        sleep "$rest"
        if ! env $cfg caffeinate -i "$bin" profile-decode "$model" $extra \
                >"$out/profile" 2>"$out/diagnostics"; then
            cat "$out/diagnostics" >&2
            echo "profile-decode failed in repetition $r ($cfg)" >&2
            exit 1
        fi
        if [[ " $cfg " == *" BIBBITY_GEMV_SCHEDULE=weighted "* ]] &&
           ! grep -qx 'GEMV schedule weighted' "$out/diagnostics"; then
            cat "$out/diagnostics" >&2
            echo 'Weighted scheduling needs BIBBITY_CPU_CLASSES from scripts/cpu_classes.py' >&2
            exit 1
        fi
        line=$(
            awk 'function number(x) {return x ~ /^[0-9]+([.][0-9]+)?$/}
                 $1=="clean" {c=$2; t=$5}
                 $1=="p95" {p=$2}
                 /caller waiting/ {w=$5}
                 $1=="thread-busy" {b=$7; gsub(/[()]/, "", b)}
                 $1=="switches" {s=$2}
                 END {
                     if (!number(c) || !number(p) || !number(t) || !number(w) ||
                         b !~ /^[0-9]+%$/ || !number(s)) {
                         print "Missing or invalid profile-decode metrics" > "/dev/stderr"
                         exit 1
                     }
                     printf "%s %s %s %s %s %s", c, t, w, b, s, p}' "$out/profile")
        echo "$line" >>"$out/$i"
        printf 'rep %d  %-48s  ms/token %s  tok/s %s  straggler ms %s  busy %s  involuntary/tok %s  p95 ms %s\n' \
            "$r" "${cfg:-default}" $line
        i=$((i + 1))
    done
done

echo
echo "| config | median ms/token | median tok/s | straggler ms/token | thread-busy | involuntary switches/token | p95 ms in median run |"
echo "| --- | --- | --- | --- | --- | --- | --- |"
i=0
for cfg in "$@"; do
    sort -n -k1 "$out/$i" | awk -v cfg="${cfg:-default}" '{a[NR]=$0} END {
        split(a[int((NR+1)/2)], m, " ");
        printf "| %s | %s | %s | %s | %s | %s | %s |\n", cfg, m[1], m[2], m[3], m[4], m[5], m[6]}'
    i=$((i + 1))
done
