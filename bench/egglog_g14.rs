//! Companion for bench/g14.zig --closure-only. Build in an isolated /tmp Cargo
//! workspace with egglog as a read-only path dependency; see the benchmark report.
use egglog::{CommandOutput, EGraph};
use std::time::Instant;

fn program(deleted: bool) -> String {
    let mut src = String::from(
        "(relation Edge (i64 i64))\n(relation Path (i64 i64))\n(relation Payload (i64))\n",
    );
    for component in 0..16 {
        let base = component * 16;
        for step in 0..15 {
            if deleted && component == 0 && step == 7 {
                continue;
            }
            src.push_str(&format!("(Edge {} {})\n", base + step, base + step + 1));
        }
    }
    for key in 0..5000 {
        src.push_str(&format!("(Payload {key})\n"));
    }
    src.push_str("(rule ((Edge a b)) ((Path a b)))\n(rule ((Path a b) (Edge b c)) ((Path a c)))\n(run 32)\n(print-size Path)\n");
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
fn main() {
    let fresh = program(true);
    let runs = 5;
    let mut ns: u128 = 0;
    for _ in 0..runs {
        // Builtin registration and parsing are deliberately outside the timer.
        let mut graph = EGraph::default();
        let parsed = graph
            .parse_program(None, &fresh)
            .expect("parse identical fresh workload");
        let t = Instant::now();
        let out = graph.run_program(parsed).expect("run fresh workload");
        ns += t.elapsed().as_nanos();
        assert_eq!(size(&out), 1856);
    }
    println!(
        "G14b Rust egglog 3.0.0 correct fresh recompute: {:.3} ms (paths=1856, parse/init excluded)",
        ns as f64 / runs as f64 / 1e6
    );
    let mut graph = EGraph::default();
    let parsed = graph.parse_program(None, &program(false)).unwrap();
    let out = graph.run_program(parsed).unwrap();
    assert_eq!(size(&out), 1920);
    let update = graph
        .parse_program(None, "(delete (Edge 7 8))\n(run 32)\n(print-size Path)\n")
        .unwrap();
    let t = Instant::now();
    let out = graph.run_program(update).unwrap();
    println!(
        "G14b Rust delete+run: {:.3} ms (paths={}, exact truth-maintenance requires 1856)",
        t.elapsed().as_secs_f64() * 1e3,
        size(&out)
    );
}
