#!/bin/sh
# Same-CPU paired ReleaseFast benchmark:
# G32 single-DAG refinement (`refineHybridHwSchedule`) vs G33 bounded multi-choice
# E-Graph + async hardware-schedule co-selection (`refineHybridHwCoSelect`).
# Uses fresh processes (`bench/wait4.zig`), alternating trial order, and CPU pinning (`taskset -c`).
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
CPU=${G33_CPU:-6}
TRIALS=${G33_TRIALS:-5}

if [ -d /nav_env/Temp ]; then default_temp=/nav_env/Temp; else default_temp=${TMPDIR:-/tmp}; fi
DIR=${G33_BENCH_DIR:-$(mktemp -d "$default_temp/egraph-g33-bench.XXXXXX")}
LOCAL_CACHE="$DIR/local-cache"
GLOBAL_CACHE=${G33_GLOBAL_CACHE_DIR:-$DIR/global-cache}
export TMPDIR="$DIR/tmp"
mkdir -p "$LOCAL_CACHE" "$GLOBAL_CACHE" "$TMPDIR"

[ "$("$ZIG" version)" = 0.16.0 ]

"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    bench/wait4.zig -femit-bin="$DIR/wait4"
"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    --dep egraph -Mroot=bench/g33_coselect.zig -Megraph=src/root.zig -femit-bin="$DIR/g33-bench"

printf 'G33_BENCH_DIR=%s CPU=%s TRIALS=%s\n' "$DIR" "$CPU" "$TRIALS"

for case_name in fused-vs-split-exact pipeline-4stage-split scratch-swap-4stage med-3highway-co tight-budget-tie serial-nochoice-64; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g33-bench" g32 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g33-bench" g33 "$case_name"
        else
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g33-bench" g33 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g33-bench" g32 "$case_name"
        fi
        i=$((i + 1))
    done
done
