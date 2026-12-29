// Paired Rust companion benchmark for egraph G25 (v1.9.0):
//   - g25b_egg:    Unmodified Rust `egg 0.11.0 --release` on the identical 5,000-node base IR x
//                  63-block binary CFG dominator tree (cloning `EGraph` per block because `egg`
//                  lacks O(delta) dominator-scoped push/pop!).
//   - g25c_egglog: Unmodified Rust `egglog 3.0.0 --release` loading & evaluating the identical
//                  101,000-row 2-way & 3-way equi-join (`Hot(k, p) JOIN Edge(k, m) JOIN Cost(m, w)`).

use egg::{
    define_language, rewrite, CostFunction, EGraph, Extractor, Id, Language, Rewrite, Runner,
};
use std::time::Instant;

define_language! {
    enum ScopeLang {
        Num(i64),
        "zero" = Zero,
        "one" = One,
        "+" = Add([Id; 2]),
        "*" = Mul([Id; 2]),
    }
}

struct ScopeCost;
impl CostFunction<ScopeLang> for ScopeCost {
    type Cost = usize;
    fn cost<C>(&mut self, enode: &ScopeLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let op_cost = match enode {
            ScopeLang::Num(_) | ScopeLang::Zero | ScopeLang::One => 1,
            ScopeLang::Add(_) => 2,
            ScopeLang::Mul(_) => 3,
        };
        enode.fold(op_cost, |sum, id| sum.saturating_add(costs(id)))
    }
}

fn bench_g25b_egg() {
    const NUM_BLOCKS: usize = 63;
    let mut base: EGraph<ScopeLang, ()> = EGraph::default();
    let zero = base.add(ScopeLang::Zero);
    let one = base.add(ScopeLang::One);

    let mut branch_vars = Vec::with_capacity(NUM_BLOCKS);
    let mut branch_exprs = Vec::with_capacity(NUM_BLOCKS);
    for b in 0..NUM_BLOCKS {
        let vx = base.add(ScopeLang::Num((b + 1) as i64));
        let vy = base.add(ScopeLang::Num((1000 + b) as i64));
        let vz = base.add(ScopeLang::Num((2000 + b) as i64));
        let prod = base.add(ScopeLang::Mul([vx, vy]));
        let sum = base.add(ScopeLang::Add([prod, vz]));
        branch_vars.push(vx);
        branch_exprs.push(sum);
    }

    let mut chain = one;
    for i in 0..1560i64 {
        let v = base.add(ScopeLang::Num(10_000 + i));
        let a = base.add(ScopeLang::Add([chain, v]));
        chain = base.add(ScopeLang::Mul([a, one]));
    }
    base.rebuild();
    let base_nodes = base.total_size();

    let rules: Vec<Rewrite<ScopeLang, ()>> = vec![
        rewrite!("mul-0-l"; "(* zero ?a)" => "zero"),
        rewrite!("mul-0-r"; "(* ?a zero)" => "zero"),
        rewrite!("add-0-l"; "(+ zero ?a)" => "?a"),
        rewrite!("add-0-r"; "(+ ?a zero)" => "?a"),
    ];

    // Pre-order DFS cloning EGraph per dominator child (standard egg pattern without O(delta) scopes!)
    fn dfs(
        blk: usize,
        parent_eg: &EGraph<ScopeLang, ()>,
        zero: Id,
        branch_vars: &[Id],
        branch_exprs: &[Id],
        rules: &[Rewrite<ScopeLang, ()>],
        cost_sum: &mut usize,
    ) {
        let mut eg = parent_eg.clone();
        if blk > 0 {
            eg.union(branch_vars[blk], zero);
            eg.rebuild();
        }
        let runner = Runner::default()
            .with_iter_limit(3)
            .with_node_limit(50_000)
            .with_egraph(eg)
            .run(rules);
        let ext = Extractor::new(&runner.egraph, ScopeCost);
        *cost_sum += ext.find_best_cost(branch_exprs[blk]);

        let left = blk * 2 + 1;
        let right = blk * 2 + 2;
        if left < branch_vars.len() {
            dfs(
                left,
                &runner.egraph,
                zero,
                branch_vars,
                branch_exprs,
                rules,
                cost_sum,
            );
        }
        if right < branch_vars.len() {
            dfs(
                right,
                &runner.egraph,
                zero,
                branch_vars,
                branch_exprs,
                rules,
                cost_sum,
            );
        }
    }

    let runs = 3usize;
    let mut total_ns: u128 = 0;
    let mut last_sum = 0usize;
    for _ in 0..runs {
        let mut cost_sum = 0usize;
        let t0 = Instant::now();
        dfs(
            0,
            &base,
            zero,
            &branch_vars,
            &branch_exprs,
            &rules,
            &mut cost_sum,
        );
        total_ns += t0.elapsed().as_nanos();
        last_sum = cost_sum;
    }

    println!(
        "Rust egg 0.11.0 G25b 63-Blk Clone ({}n):  {:.3} ms  (cost_sum={})",
        base_nodes,
        (total_ns as f64) / (runs as f64) / 1e6,
        last_sum
    );
}

fn bench_g25c_egglog() {
    // Build the exact 101,000-row 2-way & 3-way join program once (excluding parse from timed execution).
    let mut src = String::with_capacity(3_000_000);
    src.push_str("(relation Hot (i64 i64))\n");
    src.push_str("(relation Edge (i64 i64))\n");
    src.push_str("(function Cost (i64) i64 :merge (min old new))\n");
    src.push_str("(relation Out2 (i64 i64))\n");
    src.push_str("(relation Out3 (i64 i64 i64))\n");
    for i in 0..1_000i64 {
        src.push_str(&format!("(Hot {} {})\n", i * 40, i));
    }
    for i in 0..50_000i64 {
        src.push_str(&format!("(Edge {} {})\n", i, (i * 3) % 50_000));
    }
    for i in 0..50_000i64 {
        src.push_str(&format!("(set (Cost {}) {})\n", i, (i * 7) % 10_000));
    }
    src.push_str("(rule ((Hot k p) (Edge k m)) ((Out2 k m)))\n");
    src.push_str("(rule ((Hot k p) (Edge k m) (= w (Cost m))) ((Out3 k m w)))\n");
    src.push_str("(run 1)\n");

    let mut parser_eg = egglog::EGraph::default();
    let cmds = parser_eg
        .parser
        .get_program_from_string(None, &src)
        .unwrap();

    let runs = 3usize;
    let mut total_ns: u128 = 0;
    let mut out2 = 0usize;
    let mut out3 = 0usize;
    for _ in 0..runs {
        let t0 = Instant::now();
        let mut eg = egglog::EGraph::default();
        eg.run_program(cmds.clone()).unwrap();
        total_ns += t0.elapsed().as_nanos();
        out2 = eg.get_size("Out2");
        out3 = eg.get_size("Out3");
    }

    println!(
        "Rust egglog 3.0.0 G25c 2/3-Way Join (101k): {:.3} ms  (j2={}, j3={})",
        (total_ns as f64) / (runs as f64) / 1e6,
        out2,
        out3
    );
}

fn main() {
    let arg = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "g25b_egg".to_string());
    if arg == "g25c_egglog" {
        bench_g25c_egglog();
    } else {
        bench_g25b_egg();
    }
}
