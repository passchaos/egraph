#!/bin/sh
# Reproduce isolated G30 persistent-cache and hardware-schedule measurements.
# Both Zig programs are pure Zig/zero-libc; Rust builds stay outside the checkout.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-/nav_env/tmp/opencode/zig-aarch64-linux-0.16.0/zig}
CARGO=${CARGO:-/nav_env/.cargo/bin/cargo}
export CARGO_HOME=${CARGO_HOME:-/nav_env/.cargo}
export PATH="$(dirname "$CARGO"):$PATH"
EGGLOG_PATH=${EGGLOG_PATH:-$HOME/Work/egglog}
DIR=${G30_BENCH_DIR:-/tmp/egraph-g30}
mkdir -p "$DIR/rust/src"
"$ZIG" build-exe -OReleaseFast bench/wait4.zig -femit-bin="$DIR/wait4"
"$ZIG" build-exe -OReleaseFast --dep egraph -Mroot=bench/g30_child.zig -Megraph=src/root.zig -femit-bin="$DIR/zig-child"
cat > "$DIR/rust/Cargo.toml" <<EOF
[package]
name = "g30_rust_bench"
version = "0.1.0"
edition = "2021"
[dependencies]
egglog = { path = "$EGGLOG_PATH" }
EOF
cp bench/egg_egglog_g30_v24_mmap_zonemap_hwp.rs "$DIR/rust/src/main.rs"
"$CARGO" build --release --manifest-path "$DIR/rust/Cargo.toml"
"$DIR/zig-child" prep
for trial in 1 2 3; do
    printf '\n=== G30 paired Linux wait4 trial %s ===\n' "$trial"
    for mode in g30a_2m g30a_200k g30b g30c; do
        printf '[Zig %s]\n' "$mode"
        "$DIR/wait4" "$DIR/zig-child" "$mode"
    done
    for mode in g30a g30b; do
        printf '[Rust egglog %s]\n' "$mode"
        "$DIR/wait4" "$DIR/rust/target/release/g30_rust_bench" "$mode"
    done
done
