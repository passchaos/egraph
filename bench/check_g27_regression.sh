#!/bin/sh
# Same Zig compiler, unchanged G27c benchmark/data, identical allocator/writer.
# Archive immutable library sources in /tmp; never check out or modify another revision.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
DIR=${G27_BENCH_DIR:-$(mktemp -d /tmp/egraph-g27-compare.XXXXXX)}
BASELINE=17203b1ed7a11d588f5d3b0d3c562a563c7bc75b
HISTORICAL=25cc64c
mkdir -p "$DIR/baseline" "$DIR/historical"
for variant in baseline historical; do
    if [ "$variant" = baseline ]; then ref=$BASELINE; else ref=$HISTORICAL; fi
    git archive "$ref" src | tar -x -C "$DIR/$variant"
    git show "$ref:bench/g27.zig" > "$DIR/$variant/g27.zig"
    cmp bench/g27.zig "$DIR/$variant/g27.zig"
    "$ZIG" build-exe -OReleaseFast --dep egraph -Mroot=bench/g27_ro.zig \
        -Megraph="$DIR/$variant/src/root.zig" -femit-bin="$DIR/$variant-bin"
done
"$ZIG" build-exe -OReleaseFast --dep egraph -Mroot=bench/g27_ro.zig \
    -Megraph=src/root.zig -femit-bin="$DIR/current-bin"
printf 'Immutable baseline: %s; historical: %s; binaries: %s\n' "$BASELINE" "$HISTORICAL" "$DIR"
for trial in 1 2 3 4 5; do
    printf '\n=== Identical G27c workload trial %s ===\n' "$trial"
    if [ $((trial % 2)) -eq 0 ]; then order='current baseline historical'; else order='historical baseline current'; fi
    for variant in $order; do
        printf '[%s]\n' "$variant"
        if [ -n "${G27_CPU:-}" ]; then
            taskset -c "$G27_CPU" "$DIR/$variant-bin"
        else
            "$DIR/$variant-bin"
        fi
    done
done
