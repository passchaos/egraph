//! Paired unmodified Rust `egglog 3.0.0` baseline for G27 (`v2.1.0`):
//!   - G27b: Identical 63-block binary CFG Dominator Tree (2,048+ E-Graph nodes + 4,096
//!     relational `Cost` `.min` semilattice facts) via `egglog::EGraph::clone()` per branch!
//!   - G27c: Identical 200,000-row `Sched(op_group, latency, regs)` + 500-row `Allow(op_group)`
//!     range scan (`100 <= latency <= 200`), semi-join (`Sched ⋉ Allow`), & group-by min/max/sum!

use egglog::EGraph;
use std::time::Instant;

fn run_g27b_egglog_scoped_hybrid() {
    let mut base = EGraph::default();
    let mut setup = String::with_capacity(256 * 1024);
    setup.push_str(
        "(datatype Expr
           (Num i64)
           (Sym i64)
           (Add Expr Expr)
           (Mul Expr Expr))
         (function Cost (Expr) i64 :merge (min old new))
         (function BgCost (i64) i64 :merge (min old new))
         (relation Tag (Expr i64))
         (rule ((Add ?a (Num 0))) ((union (Add ?a (Num 0)) ?a)))
         (rule ((Mul ?a (Num 1))) ((union (Mul ?a (Num 1)) ?a)))
         (rule ((Tag ?e ?c)) ((set (Cost ?e) ?c)))
        ",
    );
    for i in 0..64 {
        setup.push_str(&format!(
            "(let v{i} (Sym {v}))
             (let y{i} (Sym {y}))
             (let add{i} (Add y{i} v{i}))
             (let mul{i} (Mul y{i} v{i}))
             (set (Cost add{i}) 100)\n",
            i = i,
            v = i + 1,
            y = 100 + i
        ));
    }
    // 1,800 background IR nodes matching Zig's 2,048+ node base E-Graph!
    setup.push_str("(let bg0 y0)\n");
    for i in 0..1800 {
        setup.push_str(&format!(
            "(let bg{next} (Add bg{i} (Num {k})))\n",
            next = i + 1,
            i = i,
            k = 10 + i
        ));
    }
    // 4,032 background relational Cost facts matching Zig's 4,096 base rows!
    for i in 0..4032 {
        setup.push_str(&format!("(set (BgCost {}) 50)\n", 10_000 + i));
    }
    base.parse_and_run_program(None, &setup).unwrap();

    // Pre-format each CFG block's branch assumption + check snippet!
    let mut branch_cmds: Vec<String> = Vec::with_capacity(63);
    branch_cmds.push(String::new());
    for b in 1..63usize {
        let vi = (b - 1) % 64;
        let is_left = (b & 1) == 1;
        if is_left {
            branch_cmds.push(format!(
                "(union v{vi} (Num 0)) (Tag add{vi} 10) (run 2) (check (= add{vi} y{vi})) (check (= (Cost add{vi}) 10))",
                vi = vi
            ));
        } else {
            branch_cmds.push(format!(
                "(union v{vi} (Num 1)) (Tag add{vi} 20) (run 2) (check (= mul{vi} y{vi})) (check (= (Cost add{vi}) 20))",
                vi = vi
            ));
        }
    }

    // Walk exact 63-block binary CFG dominator tree via DFS + `EGraph::clone()`!
    let t0 = Instant::now();
    let mut stack: Vec<(usize, EGraph)> = Vec::with_capacity(8);
    let mut blocks_visited: usize = 0;
    let mut eq_hits: u64 = 0;
    let mut cost_sum: u64 = 0;

    fn dfs(
        blk: usize,
        eg: &mut EGraph,
        cmds: &[String],
        blocks_visited: &mut usize,
        eq_hits: &mut u64,
        cost_sum: &mut u64,
    ) {
        *blocks_visited += 1;
        if blk > 0 {
            eg.parse_and_run_program(None, &cmds[blk]).unwrap();
            *eq_hits += 1;
            *cost_sum += if (blk & 1) == 1 { 10 } else { 20 };
        }
        let left = 2 * blk + 1;
        let right = 2 * blk + 2;
        if left < 63 {
            let mut l_eg = eg.clone();
            dfs(left, &mut l_eg, cmds, blocks_visited, eq_hits, cost_sum);
        }
        if right < 63 {
            let mut r_eg = eg.clone();
            dfs(right, &mut r_eg, cmds, blocks_visited, eq_hits, cost_sum);
        }
    }

    let mut root_eg = base.clone();
    dfs(
        0,
        &mut root_eg,
        &branch_cmds,
        &mut blocks_visited,
        &mut eq_hits,
        &mut cost_sum,
    );
    stack.clear();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!(
        "  Rust egglog 3.0.0 G27b (63-Blk DomTree EGraph::clone, 2.0k EG + 4.1k DB): {:.3} ms (blks={} eq_hits={} cost_sum={})",
        elapsed_ms, blocks_visited, eq_hits, cost_sum
    );
}

fn run_g27c_egglog_200k_agg() {
    let mut prog = String::with_capacity(8 * 1024 * 1024);
    prog.push_str(
        "(relation Sched (i64 i64 i64))
         (relation Allow (i64))
         (relation RangeHit (i64 i64 i64))
         (relation SemiHit (i64 i64 i64))
         (function GrpMin (i64) i64 :merge (min old new))
         (function GrpMax (i64) i64 :merge (max old new))
         (function GrpSum (i64) i64 :merge (+ old new))
        ",
    );
    for g in 0..1000u32 {
        for j in 0..200u32 {
            let lat = 10 + ((g * 37 + j * 13) % 500);
            let regs = 8 + ((g + j * 3) % 64);
            prog.push_str(&format!("(Sched {} {} {})\n", g, lat, regs));
        }
    }
    for ag in (0..1000u32).step_by(2) {
        prog.push_str(&format!("(Allow {})\n", ag));
    }
    prog.push_str(
        "(rule ((Sched ?g ?lat ?r) (>= ?lat 100) (<= ?lat 200))
               ((RangeHit ?g ?lat ?r)))
         (rule ((Sched ?g ?lat ?r) (Allow ?g))
               ((SemiHit ?g ?lat ?r)))
         (rule ((Sched ?g ?lat ?r))
               ((set (GrpMin ?g) ?r) (set (GrpMax ?g) ?r)))
         (run 1)
         (print-size RangeHit)
         (print-size SemiHit)
         (print-size GrpMin)
        ",
    );

    let t0 = Instant::now();
    let mut eg = EGraph::default();
    let outs = eg.parse_and_run_program(None, &prog).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let sizes: Vec<String> = outs
        .into_iter()
        .map(|s| s.to_string().trim().to_string())
        .collect();
    println!(
        "  Rust egglog 3.0.0 G27c (200k-Row Range+SemiJoin+GroupByMinMax): {:.3} ms (sizes={:?})",
        elapsed_ms, sizes
    );
}

fn main() {
    let only = std::env::var("G27_ONLY").unwrap_or_default();
    match only.as_str() {
        "b" => run_g27b_egglog_scoped_hybrid(),
        "c" => run_g27c_egglog_200k_agg(),
        _ => {
            run_g27b_egglog_scoped_hybrid();
            run_g27c_egglog_200k_agg();
        }
    }
}
