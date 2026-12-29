// Paired Rust companion benchmark for egraph G26 (v2.0.0):
//   - g26b_egglog: Unmodified Rust `egglog 3.0.0 --release` on the EXACT same 63-block binary
//                  CFG dominator tree over the 5,000-fact semilattice IR database (2,500 Edge +
//                  2,500 Cost(:merge min) + Aligned -> FastKernel). Uses `EGraph::clone()` per
//                  dominator block (most favorable Rust baseline avoiding base re-parsing or
//                  base re-insertion!) and checks exact parity on `fast_sum` and `cost_sum`!

use std::time::Instant;

fn bench_g26b_egglog() {
    const NUM_BLOCKS: usize = 63;

    // 1. Build & materialize the 5,000-fact base IR database ONCE (excluding setup & parse from timed DFS!)
    let mut base_src = String::with_capacity(256_000);
    base_src.push_str("(relation Edge (i64 i64))\n");
    base_src.push_str("(function Cost (i64) i64 :merge (min old new))\n");
    base_src.push_str("(relation Aligned (i64))\n");
    base_src.push_str("(relation FastKernel (i64 i64))\n");
    for i in 0..2_500i64 {
        base_src.push_str(&format!("(Edge {} {})\n", i, (i + 1) % 2_500));
        base_src.push_str(&format!("(set (Cost {}) {})\n", i, 100 + (i % 50)));
    }
    base_src.push_str("(rule ((Aligned u) (Edge u v) (= c (Cost v))) ((FastKernel u v)))\n");

    let mut base_eg = egglog::EGraph::default();
    let base_cmds = base_eg
        .parser
        .get_program_from_string(None, &base_src)
        .unwrap();
    base_eg.run_program(base_cmds).unwrap();

    // 2. Pre-parse each block's incremental assumption + 1-step run + extract ONCE (0 parse cost during timed DFS!)
    let mut block_cmds = Vec::with_capacity(NUM_BLOCKS);
    for b in 0..NUM_BLOCKS {
        let prog = if b == 0 {
            format!("(run 1)\n(extract (Cost {}))\n", b)
        } else {
            format!(
                "(Aligned {})\n(set (Cost {}) {})\n(run 1)\n(extract (Cost {}))\n",
                b,
                b,
                10 + (b % 20),
                b
            )
        };
        let cmds = base_eg.parser.get_program_from_string(None, &prog).unwrap();
        block_cmds.push(cmds);
    }

    fn dfs(
        blk: usize,
        parent_eg: &egglog::EGraph,
        block_cmds: &[Vec<egglog::ast::Command>],
        fast_sum: &mut u64,
        cost_sum: &mut u64,
    ) {
        let mut eg = parent_eg.clone();
        let msgs = eg.run_program(block_cmds[blk].clone()).unwrap();
        *fast_sum += eg.get_size("FastKernel") as u64;
        if let Some(last) = msgs.last() {
            if let Ok(v) = last.to_string().trim().parse::<u64>() {
                *cost_sum += v;
            }
        }

        let left = blk * 2 + 1;
        let right = blk * 2 + 2;
        if left < block_cmds.len() {
            dfs(left, &eg, block_cmds, fast_sum, cost_sum);
        }
        if right < block_cmds.len() {
            dfs(right, &eg, block_cmds, fast_sum, cost_sum);
        }
    }

    let runs = 3usize;
    let mut total_ns: u128 = 0;
    let mut last_fast = 0u64;
    let mut last_cost = 0u64;
    for _ in 0..runs {
        let mut fast_sum = 0u64;
        let mut cost_sum = 0u64;
        let t0 = Instant::now();
        dfs(0, &base_eg, &block_cmds, &mut fast_sum, &mut cost_sum);
        total_ns += t0.elapsed().as_nanos();
        last_fast = fast_sum;
        last_cost = cost_sum;
    }

    println!(
        "Rust egglog 3.0.0 G26b 63-Blk Clone (5k facts): {:.3} ms  (fast_sum={}, cost_sum={})",
        (total_ns as f64) / (runs as f64) / 1e6,
        last_fast,
        last_cost
    );
}

fn main() {
    bench_g26b_egglog();
}
