//! Honest companion for bench/g15.zig --dred-only (10,098 facts / 32-deep chains
//! with local alternative shortcuts). Build in an isolated /tmp Cargo workspace
//! with ~/Work/egglog as a read-only path dependency; never modify ~/Work/egglog.
use egglog::{CommandOutput, EGraph};
use std::time::Instant;

fn program(components: usize, removed: bool) -> String {
    let mut src = String::from("(relation Edge (i64 i64))\n(relation Path (i64 i64))\n");
    for component in 0..components {
        let base = component * 33;
        for step in 0..32 {
            if removed && component < 2 && step == 30 {
                continue;
            }
            src.push_str(&format!("(Edge {} {})\n", base + step, base + step + 1));
        }
        src.push_str(&format!("(Edge {} {})\n", base + 29, base + 31));
    }
    src.push_str("(rule ((Edge a b)) ((Path a b)))\n(rule ((Path a b) (Edge b c)) ((Path a c)))\n(run 256)\n(print-size Path)\n");
    src
}

fn size(outputs: &[CommandOutput]) -> usize {
    outputs
        .iter()
        .find_map(|out| match out {
            CommandOutput::PrintFunctionSize(n) => Some(*n),
            _ => None,
        })
        .expect("size output")
}

fn bench_scale(components: usize) {
    let expected_full = components * 528;
    let expected_after = expected_full - 4;
    let fresh = program(components, true);
    let runs = 3;
    let mut ns: u128 = 0;
    for _ in 0..runs {
        // Builtin registration and AST parsing are outside the timed execution window.
        let mut graph = EGraph::default();
        let parsed = graph.parse_program(None, &fresh).expect("parse fresh");
        let t = Instant::now();
        let out = graph.run_program(parsed).expect("run fresh");
        ns += t.elapsed().as_nanos();
        assert_eq!(size(&out), expected_after);
    }
    println!(
        "G15a Rust egglog 3.0.0 exact fresh recompute ({} facts): {:.3} ms (paths={}, parse/init excluded)",
        components * 561,
        ns as f64 / runs as f64 / 1e6,
        expected_after
    );

    // Also verify whether egglog's built-in `(delete ...)` retracts derived Path rows.
    let mut graph = EGraph::default();
    let parsed = graph
        .parse_program(None, &program(components, false))
        .unwrap();
    let out = graph.run_program(parsed).unwrap();
    assert_eq!(size(&out), expected_full);
    let retract = "(delete (Edge 30 31))\n(delete (Edge 63 64))\n(run 256)\n(print-size Path)\n";
    let parsed_del = graph.parse_program(None, retract).unwrap();
    let t = Instant::now();
    let out = graph.run_program(parsed_del).unwrap();
    println!(
        "G15a Rust delete+run ({} facts): {:.3} ms (paths={}, exact truth-maintenance requires {} — NOT equivalent)",
        components * 561,
        t.elapsed().as_secs_f64() * 1e3,
        size(&out),
        expected_after
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--100k") {
        bench_scale(179);
    } else if args.iter().any(|a| a == "--both") {
        bench_scale(18);
        bench_scale(179);
    } else {
        bench_scale(18);
    }
}
