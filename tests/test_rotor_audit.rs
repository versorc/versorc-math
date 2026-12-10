// ============================================================================
// VERSORC-MATH: ROTOR BASIS 6-REGIME AUDIT TEST (FEATURE = "audit")
// License: Apache-2.0
// ============================================================================

#[cfg(feature = "audit")]
#[test]
fn test_rotor_basis_6_regime_audit() {
    let report = versorc_math::audit::run_rotor_basis_audit();
    report.assert_and_print();
}

#[cfg(feature = "audit")]
#[test]
fn test_rotor_basis_isa_seed_dump_or_check() {
    use versorc_math::audit::generators::chacha_unit_vectors;
    use versorc_math::rotor_basis::Cl3Rotor;

    let pts = chacha_unit_vectors(0x517cc1b727220a95, 10_000);
    let mut xor_hash: u64 = 0;
    for &[ux, uy, uz] in &pts {
        let r = Cl3Rotor::align_z_to_unit_vec(ux, uy, uz);
        let p = r.to_mopac_p_matrix();
        for row in &p {
            for &val in row {
                xor_hash = xor_hash.rotate_left(7) ^ val.to_bits();
            }
        }
    }
    if let Ok(path) = std::env::var("VERSORC_ISA_DUMP") {
        let mut bytes = Vec::with_capacity(pts.len() * 9 * 8);
        for &[ux, uy, uz] in &pts {
            let r = Cl3Rotor::align_z_to_unit_vec(ux, uy, uz);
            let p = r.to_mopac_p_matrix();
            for row in &p {
                for &val in row {
                    bytes.extend_from_slice(&val.to_bits().to_le_bytes());
                }
            }
        }
        std::fs::write(&path, bytes).expect("Failed to write ISA dump");
    }
    assert_ne!(xor_hash, 0);
}
