//! Paired unmodified Rust `egglog 3.0.0` baselines for G30 (`v2.4.0`):
//!   - G30a: Identical 200,000-row zoned `Kern(id, lat, sym)` selective range query (`3100 <= lat <= 3250`)
//!     + rare symbol secondary lookup (`sym == "swiglu_fp8_rare"`) in Rust `egglog 3.0.0`!
//!   - G30b: Identical 200,000-row base + 16-session append log selective query in Rust `egglog 3.0.0`!

use egglog::EGraph as EgglogGraph;
use std::time::Instant;

fn run_g30a_egglog_200k_selective() {
    let num_rows: usize = 200_000;
    let zone_rows: usize = 65_536;
    let syms = [
        "conv2d_implicit_gemm",
        "flash_attn_v3",
        "gemm_bf16_tma",
        "layernorm_vec4",
        "rmsnorm_fused",
        "rope_inplace",
        "softmax_online",
        "swiglu_fp8_rare",
    ];
    let target_z = (num_rows - 1) / zone_rows;
    let rare_start = target_z * zone_rows + 1000;

    let mut prog = String::with_capacity(num_rows * 44);
    prog.push_str(
        "(relation Kern (i64 i64 String))
         (relation SelHit (i64 i64))
         (relation SymHit (i64))
        ",
    );
    for i in 0..num_rows {
        let z = i / zone_rows;
        let lat = z * 1000 + 10 + ((i.wrapping_mul(17)) % 500);
        let sym = if i >= rare_start && i < rare_start + 16 {
            syms[7]
        } else {
            syms[i % 7]
        };
        prog.push_str(&format!("(Kern {} {} \"{}\")\n", i, lat, sym));
    }
    prog.push_str(
        "(rule ((Kern ?id ?lat ?s) (>= ?lat 3100) (<= ?lat 3250)) ((SelHit ?id ?lat)))
         (rule ((Kern ?id ?lat \"swiglu_fp8_rare\")) ((SymHit ?id)))
         (run 1)
        ",
    );

    let mut eg = EgglogGraph::default();
    let parsed = eg.parser.get_program_from_string(None, &prog).unwrap();
    let t0 = Instant::now();
    eg.run_program(parsed).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(eg.get_size("Kern"), 200_000);
    assert_eq!(eg.get_size("SelHit"), 1022);
    assert_eq!(eg.get_size("SymHit"), 16);
    println!(
        "  Rust egglog 3.0.0 G30a (200k-row Kern selective range + symbol lookup, pre-parsed AST): {:.3} ms",
        ms
    );
}

fn run_g30b_egglog_16_sessions() {
    let num_rows: usize = 200_000;
    let zone_rows: usize = 65_536;
    let mut prog = String::with_capacity((num_rows + 512) * 32);
    prog.push_str(
        "(relation Kern (i64 i64 i64))
         (relation SelHit (i64 i64))
        ",
    );
    for i in 0..num_rows {
        let z = i / zone_rows;
        let lat = z * 1000 + 10 + ((i.wrapping_mul(17)) % 500);
        let rare_start = ((num_rows - 1) / zone_rows) * zone_rows + 1000;
        let sym = if i >= rare_start && i < rare_start + 16 {
            7
        } else {
            i % 7
        };
        prog.push_str(&format!("(Kern {} {} {})\n", i, lat, sym));
    }
    for d in 0..16usize {
        for j in 0..16usize {
            prog.push_str(&format!(
                "(Kern {} {} 7)\n",
                500_000 + d * 16 + j,
                3100 + j * 5
            ));
        }
    }
    prog.push_str(
        "(rule ((Kern ?id ?lat ?s) (>= ?lat 3100) (<= ?lat 3250)) ((SelHit ?id ?lat)))
         (run 1)
        ",
    );

    let mut eg = EgglogGraph::default();
    let parsed = eg.parser.get_program_from_string(None, &prog).unwrap();
    let t0 = Instant::now();
    eg.run_program(parsed).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(eg.get_size("Kern"), 200_256);
    assert_eq!(eg.get_size("SelHit"), 1278);
    println!(
        "  Rust egglog 3.0.0 G30b (200k-row + 16-session log selective query, pre-parsed AST): {:.3} ms",
        ms
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "g30a" => run_g30a_egglog_200k_selective(),
        "g30b" => run_g30b_egglog_16_sessions(),
        _ => {
            run_g30a_egglog_200k_selective();
            run_g30b_egglog_16_sessions();
        }
    }
}
