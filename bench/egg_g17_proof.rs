use egg::*;
use std::time::Instant;

define_language! {
    enum ProofLang {
        "f" = F(Id),
        "+" = Add([Id; 2]),
        Sym(Symbol),
    }
}

fn bench_chain_32() {
    let mut eg: EGraph<ProofLang, ()> = EGraph::default().with_explanations_enabled();
    let mut cur_a = eg.add(ProofLang::Sym(Symbol::from("a")));
    let mut cur_b = eg.add(ProofLang::Sym(Symbol::from("b")));
    let a0 = cur_a;
    let b0 = cur_b;
    for _ in 0..32 {
        cur_a = eg.add(ProofLang::F(cur_a));
        cur_b = eg.add(ProofLang::F(cur_b));
    }
    eg.union_trusted(a0, b0, "base-eq");
    eg.rebuild();

    let mut lhs = RecExpr::default();
    let mut ra = lhs.add(ProofLang::Sym(Symbol::from("a")));
    for _ in 0..32 {
        ra = lhs.add(ProofLang::F(ra));
    }
    let mut rhs = RecExpr::default();
    let mut rb = rhs.add(ProofLang::Sym(Symbol::from("b")));
    for _ in 0..32 {
        rb = rhs.add(ProofLang::F(rb));
    }

    let runs = 30usize;
    let mut total_ns = 0u128;
    let mut flat_len = 0usize;
    for _ in 0..runs {
        let t0 = Instant::now();
        let mut exp = eg.explain_equivalence(&lhs, &rhs);
        let flat = exp.make_flat_explanation();
        total_ns += t0.elapsed().as_nanos();
        flat_len = flat.len();
    }
    println!(
        "G17b Rust egg 0.11.0 Chain-32 explain_equivalence: {:7.2} us  (flat_steps={})",
        total_ns as f64 / runs as f64 / 1e3,
        flat_len
    );
}

fn bench_diamond(depth: usize) {
    let mut eg: EGraph<ProofLang, ()> = EGraph::default().with_explanations_enabled();
    let mut cur_a = eg.add(ProofLang::Sym(Symbol::from("a")));
    let mut cur_b = eg.add(ProofLang::Sym(Symbol::from("b")));
    let a0 = cur_a;
    let b0 = cur_b;
    for _ in 0..depth {
        cur_a = eg.add(ProofLang::Add([cur_a, cur_a]));
        cur_b = eg.add(ProofLang::Add([cur_b, cur_b]));
    }
    eg.union_trusted(a0, b0, "base-eq");
    eg.rebuild();

    let mut lhs = RecExpr::default();
    let mut ra = lhs.add(ProofLang::Sym(Symbol::from("a")));
    for _ in 0..depth {
        ra = lhs.add(ProofLang::Add([ra, ra]));
    }
    let mut rhs = RecExpr::default();
    let mut rb = rhs.add(ProofLang::Sym(Symbol::from("b")));
    for _ in 0..depth {
        rb = rhs.add(ProofLang::Add([rb, rb]));
    }

    let runs = if depth >= 12 { 5usize } else { 20usize };
    let mut total_ns = 0u128;
    let mut tree_len = 0usize;
    for _ in 0..runs {
        let t0 = Instant::now();
        let exp = eg.explain_equivalence(&lhs, &rhs);
        total_ns += t0.elapsed().as_nanos();
        tree_len = exp.explanation_trees.len();
    }
    println!(
        "G17b Rust egg 0.11.0 Diamond-{:2} (2^{:2} leaves): {:7.2} us  (tree_terms={})",
        depth,
        depth,
        total_ns as f64 / runs as f64 / 1e3,
        tree_len
    );
}

fn main() {
    bench_chain_32();
    for depth in [8usize, 12, 16] {
        bench_diamond(depth);
    }
}
