use versorc_math::prelude::*;

#[test]
fn test_versor_sandwich_norm_and_distance_preservation() {
    let rotor = PlanarRotor::from_angle(std::f32::consts::FRAC_PI_4); // 45 degrees
    let v1 = [3.0f32, 4.0f32]; // Norm = 5.0
    let v2 = [-1.0f32, 2.0f32];

    let norm_v1_orig = (v1[0] * v1[0] + v1[1] * v1[1]).sqrt();
    let dist_orig = ((v1[0] - v2[0]).powi(2) + (v1[1] - v2[1]).powi(2)).sqrt();

    let v1_rot = rotor.rotate_2d(&v1);
    let v2_rot = rotor.rotate_2d(&v2);

    // Exact analytical 45-degree rotation: (x cos - y sin, x sin + y cos)
    let c = std::f32::consts::FRAC_1_SQRT_2;
    assert!((v1_rot[0] - (3.0 * c - 4.0 * c)).abs() < 1e-5);
    assert!((v1_rot[1] - (3.0 * c + 4.0 * c)).abs() < 1e-5);

    // Composing R(45 deg) * R(45 deg) == R(90 deg): [3, 4] -> [-4, 3]
    let r90 = rotor.compose(&rotor);
    let v1_90 = r90.rotate_2d(&v1);
    assert!((v1_90[0] - (-4.0)).abs() < 1e-5);
    assert!((v1_90[1] - 3.0).abs() < 1e-5);

    // Reversing restores original vector
    let v1_back = r90.reverse().rotate_2d(&v1_90);
    assert!((v1_back[0] - v1[0]).abs() < 1e-5);
    assert!((v1_back[1] - v1[1]).abs() < 1e-5);

    let norm_v1_rot = (v1_rot[0] * v1_rot[0] + v1_rot[1] * v1_rot[1]).sqrt();
    let dist_rot = ((v1_rot[0] - v2_rot[0]).powi(2) + (v1_rot[1] - v2_rot[1]).powi(2)).sqrt();

    assert!(
        (norm_v1_rot - norm_v1_orig).abs() < 1e-6,
        "Versor must strictly preserve vector norms"
    );
    assert!(
        (dist_rot - dist_orig).abs() < 1e-6,
        "Versor must strictly preserve Euclidean distances"
    );
}

#[test]
fn test_planar_spinor_bank_rope_equivalence() {
    let dim = 8;
    let pos = 5;
    let base = 10000.0f32;
    let bank = PlanarSpinorBank::from_rope(dim, pos, base);

    let orig = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut vec = orig.clone();
    let norm_before: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();

    bank.apply_in_place(&mut vec);

    // Exact analytical LLaMA interleaved RoPE coordinate verification
    for i in 0..(dim / 2) {
        let th = (pos as f32) / base.powf((2 * i) as f32 / dim as f32);
        let (s, c) = th.sin_cos();
        let u = orig[2 * i];
        let v = orig[2 * i + 1];
        assert!((vec[2 * i] - (u * c - v * s)).abs() < 1e-5);
        assert!((vec[2 * i + 1] - (u * s + v * c)).abs() < 1e-5);
    }

    let norm_after: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm_after - norm_before).abs() < 1e-5,
        "PlanarSpinorBank must be an exact L2 isometry"
    );

    // NeoX split-half layout exact coordinate verification
    let mut vec_neox = orig.clone();
    bank.apply_in_place_neox(&mut vec_neox);
    let half = dim / 2;
    for i in 0..half {
        let th = (pos as f32) / base.powf((2 * i) as f32 / dim as f32);
        let (s, c) = th.sin_cos();
        let u = orig[i];
        let v = orig[i + half];
        assert!((vec_neox[i] - (u * c - v * s)).abs() < 1e-5);
        assert!((vec_neox[i + half] - (u * s + v * c)).abs() < 1e-5);
    }
}
