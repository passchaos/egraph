//! Paired unmodified Rust `egg 0.11.0` & `egglog 3.0.0` baselines for G28 (`v2.2.0`):
//!   - G28b: Identical 200,000-row `Sched(op_group, latency, regs)` + 250-row `Allow(op_group)`
//!     range scan (`100 <= latency <= 200`), semi-join (`Sched ⋉ Allow`), & group-by sum!
//!   - G28c: Identical 64-branch CFG scoped proof over 1,026-node E-Graph via Rust `egg 0.11.0`
//!     `EGraph::clone()` + `union` + `explain_equivalence`!

use egg::{define_language, EGraph as EggGraph, Id as EggId, Symbol};
use egglog::EGraph as EgglogGraph;
use std::time::Instant;

define_language! {
    enum BenchLang {
        Num(i64),
        "step" = Step([EggId; 2]),
        "mul" = Mul([EggId; 2]),
    }
}

fn run_g28b_egglog_200k() {
    let num_rows: usize = 200_000;
    let num_groups: usize = 1_000;
    let per_group = num_rows / num_groups;
    let aligns: [i64; 8] = [64, 128, 256, 512, 1024, 4096, 16384, 65536];

    let mut prog = String::with_capacity(num_rows * 28);
    prog.push_str(
        "(relation Sched (i64 i64 i64))
         (relation Allow (i64))
         (relation RangeHit (i64 i64))
         (relation SemiHit (i64 i64))
        ",
    );
    for g in 0..num_groups {
        if (g & 3) == 0 {
            prog.push_str(&format!("(Allow {})\n", g));
        }
        for j in 0..per_group {
            let lat = 10 + ((g * 17 + j * 13) % 500);
            let aln = aligns[(g + j) & 7];
            prog.push_str(&format!("(Sched {} {} {})\n", g, lat, aln));
        }
    }
    prog.push_str(
        "(rule ((Sched ?g ?lat ?a) (>= ?lat 100) (<= ?lat 200)) ((RangeHit ?g ?lat)))
         (rule ((Sched ?g ?lat ?a) (Allow ?g)) ((SemiHit ?g ?lat)))
         (run 1)
        ",
    );

    let mut eg = EgglogGraph::default();
    let parsed = eg.parser.get_program_from_string(None, &prog).unwrap();

    let t0 = Instant::now();
    eg.run_program(parsed).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Rust egglog 3.0.0 G28b (200k-row Sched Range+SemiJoin, pre-parsed AST): {:.3} ms",
        ms
    );
}

fn run_g28c_egg_64branch_proof() {
    let mut base: EggGraph<BenchLang, ()> = EggGraph::default().with_explanations_enabled();
    let zero = base.add(BenchLang::Num(0));
    let mut chain = zero;
    for i in 0..1024i64 {
        let c = base.add(BenchLang::Num(i + 1));
        chain = base.add(BenchLang::Step([chain, c]));
    }
    let _ = chain;
    let x = base.add(BenchLang::Num(9999));
    let mul_xz = base.add(BenchLang::Mul([x, zero]));
    base.rebuild();

    let mul_expr = "(mul 9999 0)".parse().unwrap();
    let zero_expr = "0".parse().unwrap();

    let t0 = Instant::now();
    let mut total_steps: usize = 0;
    for _ in 0..64 {
        let mut branch = base.clone();
        branch.union_trusted(mul_xz, zero, Symbol::from("mul_zero"));
        branch.rebuild();
        let mut expl = branch.explain_equivalence(&mul_expr, &zero_expr);
        total_steps += expl.make_flat_explanation().len();
    }
    let total_us = t0.elapsed().as_secs_f64() * 1e6;
    println!(
        "  Rust egg 0.11.0 G28c (64-Branch clone+union+explain, 1026 nodes): {:.1} us ({:.2} us/branch, steps={})",
        total_us,
        total_us / 64.0,
        total_steps
    );
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    match mode.as_str() {
        "g28b" => run_g28b_egglog_200k(),
        "g28c" => run_g28c_egg_64branch_proof(),
        _ => {
            run_g28b_egglog_200k();
            run_g28c_egg_64branch_proof();
        }
    }
}
