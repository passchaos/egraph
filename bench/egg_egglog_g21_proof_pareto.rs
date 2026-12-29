use egg::{define_language, rewrite, EGraph as EggEGraph, Id, RecExpr, Runner};
use egglog::EGraph as EgglogEGraph;
use std::time::Instant;

define_language! {
    enum ProofLang {
        Num(i64),
        "add" = Add([Id; 2]),
        "neg" = Neg(Id),
    }
}

fn bench_egg_chain32(runs: usize) {
    let rules = vec![rewrite!("add-zero"; "(add ?x 0)" => "?x")];
    let mut lhs_s = String::from("(add 7 0)");
    let mut rhs_s = String::from("7");
    for _ in 0..32 {
        lhs_s = format!("(neg {lhs_s})");
        rhs_s = format!("(neg {rhs_s})");
    }
    let lhs: RecExpr<ProofLang> = lhs_s.parse().unwrap();
    let rhs: RecExpr<ProofLang> = rhs_s.parse().unwrap();

    let mut sat_ns = 0u128;
    let mut exp_ns = 0u128;
    let mut steps = 0usize;
    for _ in 0..runs {
        let t0 = Instant::now();
        let mut eg = EggEGraph::<ProofLang, ()>::default().with_explanations_enabled();
        let l_id = eg.add_expr(&lhs);
        let r_id = eg.add_expr(&rhs);
        let mut runner = Runner::default().with_egraph(eg).run(&rules);
        assert_eq!(runner.egraph.find(l_id), runner.egraph.find(r_id));
        let t1 = Instant::now();
        let mut expl = runner.egraph.explain_equivalence(&lhs, &rhs);
        let flat = expl.make_flat_explanation();
        let t2 = Instant::now();
        sat_ns += (t1 - t0).as_nanos();
        exp_ns += (t2 - t1).as_nanos();
        steps = flat.len();
    }
    println!(
        "G21c Rust egg 0.11.0 Chain-32 (sat/explain): {:6.2} / {:6.2} us  (flat_steps={}, no independent verifier)",
        sat_ns as f64 / runs as f64 / 1e3,
        exp_ns as f64 / runs as f64 / 1e3,
        steps
    );
}

fn bench_egglog_chain32(runs: usize) {
    let mut prog = String::from(
        "(datatype Expr (Num i64) (Add Expr Expr) (Neg Expr))\n\
         (let z (Num 0))\n\
         (let x (Num 7))\n\
         (let l_0 (Add x z))\n\
         (let r_0 x)\n",
    );
    for k in 0..32 {
        prog.push_str(&format!(
            "(let l_{next} (Neg l_{k}))\n(let r_{next} (Neg r_{k}))\n",
            k = k,
            next = k + 1
        ));
    }
    let rules = "(rewrite (Add ?v (Num 0)) ?v)\n(run 8)\n(check (= l_32 r_32))\n";

    let mut sat_ns = 0u128;
    for _ in 0..runs {
        let mut eg = EgglogEGraph::default();
        let scmds = eg.parser.get_program_from_string(None, &prog).unwrap();
        let rcmds = eg.parser.get_program_from_string(None, rules).unwrap();
        eg.run_program(scmds).unwrap();
        let t0 = Instant::now();
        eg.run_program(rcmds).unwrap();
        sat_ns += t0.elapsed().as_nanos();
    }
    println!(
        "G21c Rust egglog 3.0.0 Chain-32 (sat only):  {:6.2} us  (no proof export/verification)",
        sat_ns as f64 / runs as f64 / 1e3
    );
}

fn bench_egglog_100k_rebuild(runs: usize) {
    let mut setup = String::from("(function Cost (i64) i64 :merge (min old new))\n");
    for i in 0..100_000usize {
        setup.push_str(&format!("(set (Cost {}) {})\n", i, 1000 + (i % 500)));
    }
    let mut eg0 = EgglogEGraph::default();
    let scmds = eg0.parser.get_program_from_string(None, &setup).unwrap();
    let mut total_ns = 0u128;
    for _ in 0..runs {
        let mut eg = EgglogEGraph::default();
        let t0 = Instant::now();
        eg.run_program(scmds.clone()).unwrap();
        total_ns += t0.elapsed().as_nanos();
    }
    println!(
        "G21b Rust egglog 3.0.0 100k Cost rebuild:  {:8.1} us  (parse excluded; no O(delta) rollback)",
        total_ns as f64 / runs as f64 / 1e3
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--proof-only") {
        bench_egg_chain32(50);
        bench_egglog_chain32(50);
    } else if args.iter().any(|a| a == "--checkpoint-only") {
        bench_egglog_100k_rebuild(3);
    } else {
        bench_egg_chain32(50);
        bench_egglog_chain32(50);
        bench_egglog_100k_rebuild(3);
    }
}
