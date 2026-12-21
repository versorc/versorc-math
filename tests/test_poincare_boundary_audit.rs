//! 256-bit `dashu-float` Boundary Audit for the Poincaré Hyperbolic Ball (`||x|| -> 1^-`).
//!
//! Run with:
//!     cargo test --release --features audit --test test_poincare_boundary_audit -- --nocapture

#![cfg(feature = "audit")]

use dashu_float::round::mode::HalfEven;
use dashu_float::FBig;

use versorc_math::poincare::{PoincarePoint, PoincarePoint64};

type F256 = FBig<HalfEven, 2>;
const PREC_BITS: usize = 256;

fn f256(v: f64) -> F256 {
    F256::try_from(v)
        .expect("finite f64 must convert to 256-bit FBig")
        .with_precision(PREC_BITS)
        .value()
}

fn oracle_mobius_add_2d(u: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    let one = f256(1.0);
    let two = f256(2.0);
    let ux = f256(u[0]);
    let uy = f256(u[1]);
    let vx = f256(v[0]);
    let vy = f256(v[1]);

    let u_sq = &ux * &ux + &uy * &uy;
    let v_sq = &vx * &vx + &vy * &vy;
    let uv = &ux * &vx + &uy * &vy;

    let num_u = &one + &two * &uv + &v_sq;
    let num_v = &one - &u_sq;
    let denom = &one + &two * &uv + &u_sq * &v_sq;

    let rx = (&num_u * &ux + &num_v * &vx) / &denom;
    let ry = (&num_u * &uy + &num_v * &vy) / &denom;
    [rx.to_f64().value(), ry.to_f64().value()]
}

fn oracle_geodesic_distance_2d(u: [f64; 2], v: [f64; 2]) -> f64 {
    let one = f256(1.0);
    let two = f256(2.0);
    let ux = f256(u[0]);
    let uy = f256(u[1]);
    let vx = f256(v[0]);
    let vy = f256(v[1]);

    let dx = &ux - &vx;
    let dy = &uy - &vy;
    let diff_sq = &dx * &dx + &dy * &dy;
    let u_sq = &ux * &ux + &uy * &uy;
    let v_sq = &vx * &vx + &vy * &vy;

    let denom = (&one - &u_sq) * (&one - &v_sq);
    let z = &one + (&two * &diff_sq) / &denom;
    let z_f64 = z.to_f64().value();
    // Use high-precision z from 256-bit arithmetic, then exact f64 acosh
    z_f64.acosh()
}

#[test]
fn test_poincare_boundary_logarithmic_sweep_against_256bit_oracle() {
    println!("\n=== POINCARE BALL BOUNDARY AUDIT (||u|| = 1 - 10^-k vs 256-BIT ORACLE) ===");
    let v_ortho = [0.0_f32, 0.35_f32];
    let v_ortho_f64 = [v_ortho[0] as f64, v_ortho[1] as f64];
    let pv = PoincarePoint::new(v_ortho.to_vec());

    for k in 1..=7 {
        let eps = 10.0_f64.powi(-k);
        let r_f32 = (1.0_f64 - eps) as f32;
        // Evaluate oracle at the exact f32 coordinate actually passed to PoincarePoint
        let r_actual = r_f32 as f64;
        let u_f64 = [r_actual, 0.0];
        let pu = PoincarePoint::new(vec![r_f32, 0.0]);

        let got_d = pu.geodesic_distance(&pv) as f64;
        let ref_d = oracle_geodesic_distance_2d(u_f64, v_ortho_f64);
        let rel_d = (got_d - ref_d).abs() / ref_d.max(1e-12);

        let got_m = pu.mobius_add(&pv);
        let ref_m = oracle_mobius_add_2d(u_f64, v_ortho_f64);
        let err_m = ((got_m.coords[0] as f64 - ref_m[0]).powi(2)
            + (got_m.coords[1] as f64 - ref_m[1]).powi(2))
        .sqrt();

        println!(
            "  k={} (1-1e-{}, r_f32={:.7}) | d_f32={:8.5} vs d_256={:8.5} (rel={:.2e}) | mobius_L2={:.2e} | ||m||={:.7}",
            k,
            k,
            r_f32,
            got_d,
            ref_d,
            rel_d,
            err_m,
            got_m.norm()
        );

        assert!(got_d.is_finite(), "geodesic_distance non-finite at k={k}");
        assert!(
            got_m.coords.iter().all(|c| c.is_finite()) && got_m.norm() < 1.0,
            "mobius_add escaped open unit ball at k={k}"
        );

        // Interior-to-near-boundary regime (k <= 5, ||u|| <= 0.99999):
        // strictly inside the f32 MAX_NORM_SQ safety clamp (1 - 1e-5)^2.
        if k <= 5 {
            assert!(
                rel_d < 1e-4,
                "geodesic_distance relative error exceeded 1e-4 at k={k}: {rel_d}"
            );
            assert!(
                err_m < 1e-5,
                "mobius_add L2 error exceeded 1e-5 at k={k}: {err_m}"
            );
        }
    }

    // Degenerate / adversarial boundary projections must stay strictly finite inside the open ball
    for bad in [
        vec![f32::INFINITY, 1.0, -2.0],
        vec![f32::NEG_INFINITY, f32::INFINITY, 0.0],
        vec![f32::NAN, 0.5, 0.25],
        vec![1e20, -1e20, 1e20],
    ] {
        let mut p = PoincarePoint::new(bad);
        p.project_to_ball();
        assert!(
            p.coords.iter().all(|c| c.is_finite()),
            "project_to_ball left non-finite coordinate: {:?}",
            p.coords
        );
        assert!(
            p.norm() < 1.0,
            "project_to_ball failed to keep point inside open unit ball: norm={}",
            p.norm()
        );
    }

    println!("\n=== POINCARE BALL f64 BOUNDARY AUDIT (||u|| = 1 - 10^-k vs 256-BIT ORACLE) ===");
    let pv64 = PoincarePoint64::new(vec![0.0_f64, 0.35_f64]);
    for k in 1..=12 {
        let eps = 10.0_f64.powi(-k);
        let r = 1.0_f64 - eps;
        let pu64 = PoincarePoint64::new(vec![r, 0.0]);
        let got_d = pu64.geodesic_distance(&pv64);
        let ref_d = oracle_geodesic_distance_2d([r, 0.0], [0.0, 0.35]);
        let rel_d = (got_d - ref_d).abs() / ref_d.max(1e-15);

        let got_m = pu64.mobius_add(&pv64);
        let ref_m = oracle_mobius_add_2d([r, 0.0], [0.0, 0.35]);
        let err_m =
            ((got_m.coords[0] - ref_m[0]).powi(2) + (got_m.coords[1] - ref_m[1]).powi(2)).sqrt();

        println!(
            "  f64 k={:2} (1-1e-{:2}) | d_f64={:9.5} vs d_256={:9.5} (rel={:.2e}) | mobius_L2={:.2e}",
            k, k, got_d, ref_d, rel_d, err_m
        );
        assert!(got_d.is_finite() && got_m.norm() < 1.0);
        assert!(
            rel_d < 1e-12,
            "PoincarePoint64 geodesic_distance rel error too large at k={k}: {rel_d}"
        );
        assert!(
            err_m < 1e-12,
            "PoincarePoint64 mobius_add L2 error too large at k={k}: {err_m}"
        );
    }
}
