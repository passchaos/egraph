#!/bin/sh
# Same-CPU paired ReleaseFast benchmark:
# G33 `.per_dag_min_makespan` vs G34 `.full_multi_objective` (2D & 3D Pareto)
# AND dominance-pruned vs unpruned single-DAG Pareto B&B.
# Uses fresh processes (`bench/wait4.zig`), alternating trial order, and CPU pinning (`taskset -c`).
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
CPU=${G34_CPU:-6}
TRIALS=${G34_TRIALS:-5}

if [ -d /nav_env/Temp ]; then default_temp=/nav_env/Temp; else default_temp=${TMPDIR:-/tmp}; fi
DIR=${G34_BENCH_DIR:-$(mktemp -d "$default_temp/egraph-g34-bench.XXXXXX")}
LOCAL_CACHE="$DIR/local-cache"
GLOBAL_CACHE=${G34_GLOBAL_CACHE_DIR:-$DIR/global-cache}
export TMPDIR="$DIR/tmp"
mkdir -p "$LOCAL_CACHE" "$GLOBAL_CACHE" "$TMPDIR"

[ "$("$ZIG" version)" = 0.16.0 ]

"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    bench/wait4.zig -femit-bin="$DIR/wait4"
"$ZIG" build-exe -OReleaseFast --cache-dir "$LOCAL_CACHE" --global-cache-dir "$GLOBAL_CACHE" \
    --dep egraph -Mroot=bench/g34_pareto.zig -Megraph=src/root.zig -femit-bin="$DIR/g34-bench"

printf 'G34_BENCH_DIR=%s CPU=%s TRIALS=%s\n' "$DIR" "$CPU" "$TRIALS"

# Part A: Single-DAG G33 min-makespan vs G34 pruned Pareto vs G34 unpruned Pareto
for case_name in near-critical-smem-regs blackwell-smem-single blackwell-3d-smem-regs pruning-stress-12n; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g33 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34_unpruned "$case_name"
        else
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34_unpruned "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g33 "$case_name"
        fi
        i=$((i + 1))
    done
done

# Part B: E-Graph Co-Selection G33 `.per_dag_min_makespan` vs G34 `.full_multi_objective`
for case_name in coselect-smem-egraph coselect-3d-pipeline serial-tie-64; do
    i=1
    while [ "$i" -le "$TRIALS" ]; do
        printf -- '--- trial=%s case=%s ---\n' "$i" "$case_name"
        if [ $((i % 2)) -eq 1 ]; then
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g33 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34 "$case_name"
        else
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g34 "$case_name"
            taskset -c "$CPU" "$DIR/wait4" "$DIR/g34-bench" g33 "$case_name"
        fi
        i=$((i + 1))
    done
done
