use versorc_math::prelude::*;

#[test]
fn test_soa_pga_motor_batch_alignment_and_transforms() {
    // SoAPgaMotorBatch16 must be exactly 512 bytes (8 x 64-byte cache lines)
    assert_eq!(std::mem::size_of::<SoAPgaMotorBatch16>(), 512);
    assert_eq!(std::mem::align_of::<SoAPgaMotorBatch16>(), 64);

    // Create 16 affine 3D points (w = 1.0) along the X axis
    let pts: [[f32; 3]; 16] = std::array::from_fn(|i| [i as f32, 0.0, 0.0]);
    let mut batch_points = SoABatch16::from_aos_3d(&pts);

    // Broadcast a translation by [10, 20, 30] to all 16 motors
    let motor = PgaMotor::from_translation(10.0, 20.0, 30.0);
    let batch_motors = SoAPgaMotorBatch16::broadcast(&motor);

    // Apply 16 motor transforms in parallel
    batch_motors.transform_points(&mut batch_points);

    for i in 0..16 {
        let expected_x = (i as f32) + 10.0;
        assert!((batch_points.x[i] - expected_x).abs() < 1e-5);
        assert!((batch_points.y[i] - 20.0).abs() < 1e-5);
        assert!((batch_points.z[i] - 30.0).abs() < 1e-5);
        assert!((batch_points.w[i] - 1.0).abs() < 1e-5);
    }

    // Verify rotation + translation + ideal-point (w == 0) preservation in SoAPgaMotorBatch16
    let mut mixed = SoABatch16::zero();
    for i in 0..16 {
        mixed.x[i] = 1.0;
        mixed.y[i] = 0.0;
        mixed.z[i] = i as f32;
        mixed.w[i] = if i % 2 == 0 { 1.0 } else { 0.0 };
    }
    let screw = PgaMotor::from_rotation_translation(
        &[0.0, 0.0, 1.0],
        std::f32::consts::FRAC_PI_2,
        &[5.0, -3.0, 2.0],
    );
    let batch_screw = SoAPgaMotorBatch16::broadcast(&screw);
    batch_screw.transform_points(&mut mixed);

    for i in 0..16 {
        if i % 2 == 0 {
            // Finite point (1, 0, i, 1) -> rot90_z = (0, 1, i) + (5, -3, 2) = (5, -2, i + 2)
            assert!((mixed.x[i] - 5.0).abs() < 1e-5);
            assert!((mixed.y[i] - (-2.0)).abs() < 1e-5);
            assert!((mixed.z[i] - (i as f32 + 2.0)).abs() < 1e-5);
            assert!((mixed.w[i] - 1.0).abs() < 1e-5);
        } else {
            // Ideal direction (1, 0, i, 0) rotates to (0, 1, i, 0) without translation
            assert!(mixed.x[i].abs() < 1e-5);
            assert!((mixed.y[i] - 1.0).abs() < 1e-5);
            assert!((mixed.z[i] - (i as f32)).abs() < 1e-5);
            assert!(mixed.w[i].abs() < 1e-5);
        }
    }
}
