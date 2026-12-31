#!/bin/sh
# CPU-only, fresh-process paired ReleaseFast G34 dual-lane / G35 multi-lane and symmetry trials.
# Pipe this script's output through tee; Zig 0.16 seekable stdout is positional.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
CPU=${G35_CPU:-6}
TRIALS=${G35_TRIALS:-5}
DIR=${G35_BENCH_DIR:-$(mktemp -d /nav_env/Temp/egraph-g35-bench.XXXXXX)}
mkdir -p "$DIR/local" "$DIR/global" "$DIR/tmp"
export TMPDIR="$DIR/tmp"
[ "$("$ZIG" version)" = 0.16.0 ]
"$ZIG" build-exe -OReleaseFast --cache-dir "$DIR/local" --global-cache-dir "$DIR/global" bench/wait4.zig -femit-bin="$DIR/wait4"
"$ZIG" build-exe -OReleaseFast --cache-dir "$DIR/local" --global-cache-dir "$DIR/global" --dep egraph -Mroot=bench/g35_multilane.zig -Megraph=src/root.zig -femit-bin="$DIR/bench"
printf 'G35_BENCH_DIR=%s CPU=%s TRIALS=%s\n' "$DIR" "$CPU" "$TRIALS"
for case_name in four-engine choice-engines; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then modes='g34 g35_m4 g35_m8'; else modes='g35_m8 g35_m4 g34'; fi
        for mode in $modes; do taskset -c "$CPU" "$DIR/wait4" "$DIR/bench" "$mode" "$case_name"; done
        i=$((i + 1))
    done
done
for case_name in homogeneous-m4 homogeneous-m8; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then modes='sym_on sym_off'; else modes='sym_off sym_on'; fi
        for mode in $modes; do taskset -c "$CPU" "$DIR/wait4" "$DIR/bench" "$mode" "$case_name"; done
        i=$((i + 1))
    done
done
