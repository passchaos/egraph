use egglog::EGraph as EgglogEGraph;
use std::time::Instant;

fn bench_egglog_batch(num_rules: usize, runs: usize) {
    let mut setup = String::from(
        "(relation IR (i64 i64))\n\
         (relation Use (i64 i64))\n\
         (relation MatchOut (i64 i64 i64))\n",
    );
    for i in 0..num_rules {
        setup.push_str(&format!("(relation Pat{i} (i64 i64))\n"));
    }
    for u in 0..5_000usize {
        let u1 = (u + 1) % 5_000;
        let u17 = (u + 17) % 5_000;
        let u3 = (u + 3) % 5_000;
        let u23 = (u + 23) % 5_000;
        setup.push_str(&format!(
            "(IR {u} {u1}) (IR {u} {u17}) (Use {u1} {u3}) (Use {u17} {u23})\n"
        ));
    }
    for i in 0..num_rules {
        for k in 0..16usize {
            let key = (i * 73 + k * 29) % 5_000;
            let tag = 10_000 + i;
            setup.push_str(&format!("(Pat{i} {key} {tag})\n"));
        }
    }

    let mut rules_src = String::new();
    for i in 0..num_rules {
        rules_src.push_str(&format!(
            "(rule ((IR x y) (Use y z) (Pat{i} x tag)) ((MatchOut x z tag)))\n"
        ));
    }
    rules_src.push_str("(run 4)\n");

    let mut eg0 = EgglogEGraph::default();
    let scmds = eg0.parser.get_program_from_string(None, &setup).unwrap();
    let rcmds = eg0
        .parser
        .get_program_from_string(None, &rules_src)
        .unwrap();

    let mut total_ns = 0u128;
    let mut rows = 0usize;
    for _ in 0..runs {
        let mut eg = EgglogEGraph::default();
        eg.run_program(scmds.clone()).unwrap();
        let t0 = Instant::now();
        eg.run_program(rcmds.clone()).unwrap();
        total_ns += t0.elapsed().as_nanos();
        rows = eg.get_size("MatchOut");
    }
    println!(
        "G22c Rust egglog 3.0.0 {:2}-Rule Compiler:   {:6.3} ms  (rows={})",
        num_rules,
        total_ns as f64 / runs as f64 / 1e6,
        rows
    );
}

fn bench_egglog_multi_epoch(runs: usize) {
    let mut setup = String::from(
        "(relation IR (i64 i64))\n\
         (relation Use (i64 i64))\n\
         (relation Hop (i64 i64))\n\
         (relation Final (i64 i64))\n",
    );
    for i in 0..32usize {
        setup.push_str(&format!(
            "(relation Pat{i} (i64 i64))\n(relation Grd{i} (i64))\n"
        ));
    }
    for u in 0..5_000usize {
        let u1 = (u + 1) % 5_000;
        let u17 = (u + 17) % 5_000;
        let u3 = (u + 3) % 5_000;
        let u23 = (u + 23) % 5_000;
        setup.push_str(&format!(
            "(IR {u} {u1}) (IR {u} {u17}) (Use {u1} {u3}) (Use {u17} {u23})\n"
        ));
    }
    for i in 0..32usize {
        for k in 0..8usize {
            let key = (i * 73 + k * 29) % 5_000;
            setup.push_str(&format!("(Pat{i} {key} {})\n", 1000 + i));
        }
        setup.push_str(&format!("(Grd{i} {})\n", 1000 + i));
    }

    let mut rules_src = String::new();
    for i in 0..32usize {
        rules_src.push_str(&format!(
            "(rule ((IR x y) (Use y z) (Pat{i} x tag)) ((Hop z tag)))\n"
        ));
    }
    for i in 0..32usize {
        rules_src.push_str(&format!(
            "(rule ((IR a b) (Hop a tag) (Grd{i} tag)) ((Final b tag)))\n"
        ));
    }
    rules_src.push_str("(run 6)\n");

    let mut eg0 = EgglogEGraph::default();
    let scmds = eg0.parser.get_program_from_string(None, &setup).unwrap();
    let rcmds = eg0
        .parser
        .get_program_from_string(None, &rules_src)
        .unwrap();

    let mut total_ns = 0u128;
    let mut rows = 0usize;
    for _ in 0..runs {
        let mut eg = EgglogEGraph::default();
        eg.run_program(scmds.clone()).unwrap();
        let t0 = Instant::now();
        eg.run_program(rcmds.clone()).unwrap();
        total_ns += t0.elapsed().as_nanos();
        rows = eg.get_size("Final");
    }
    println!(
        "G22c Rust egglog 3.0.0 64-Rule Multi-Epoch: {:6.3} ms  (final_rows={})",
        total_ns as f64 / runs as f64 / 1e6,
        rows
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--batch32") {
        bench_egglog_batch(32, 5);
    } else if args.iter().any(|a| a == "--batch64") {
        bench_egglog_batch(64, 5);
    } else if args.iter().any(|a| a == "--batch-multi") {
        bench_egglog_multi_epoch(5);
    } else {
        bench_egglog_batch(32, 5);
        bench_egglog_batch(64, 5);
        bench_egglog_multi_epoch(5);
    }
}
