#![cfg(feature = "bytemuck")]

use bytemuck::{bytes_of, from_bytes};
use versorc_math::{
    CgaTransformPushConstants, CgaVector5D, CkMultivector3D, Cl2, Cl3, Clifford3BitCacheLine64,
    Clifford3BitWord64, Clifford3G64Pair128, Clifford4Dp4aPair128, DualQuaternion,
    DyadicWalshVersor, E8Dp4aPair128, E8LatticeCodebook, GaCl3BatchPushConstants, KvQ8Block64,
    PgaLine, PgaMotor, PgaPlane, PgaPoint, PgaTransformPushConstants, PlanarRotor,
    PoincareBatchPushConstants, Quaternion, RmsNormPushConstants, RopePushConstants,
    SiluMulPushConstants, SoABatch16, SoAPgaMotorBatch16, StaBivector, StaLorentzBoost, StaSpinor,
    StaVector, TurboQuantBlock32, TurboQuantBlock64, TurboQuantCacheLine64, Universal64Accumulator,
    Universal64Chunk, VecAddPushConstants,
};

fn roundtrip_pod<T: bytemuck::Pod + PartialEq + std::fmt::Debug>(val: &T) {
    let raw = bytes_of(val);
    let restored: &T = from_bytes(raw);
    assert_eq!(restored, val);
}

#[test]
fn test_all_core_types_are_pod_and_roundtrip_without_vulkan() {
    roundtrip_pod(&Cl2::basis(1));
    roundtrip_pod(&Cl3::from_vector(&[1.0, -2.0, 3.0]));
    roundtrip_pod(&CgaVector5D::point(1.0, 2.0, 3.0));
    roundtrip_pod(&PgaMotor::from_translation(1.0, -2.0, 0.5));
    roundtrip_pod(&PgaPoint::new(1.0, 2.0, 3.0));
    roundtrip_pod(&PgaPlane::xy());
    roundtrip_pod(&PgaLine::x_axis());
    roundtrip_pod(&StaVector::new(1.0, 0.1, 0.2, 0.3));
    roundtrip_pod(&StaBivector::new(1.0, 2.0, 3.0, 0.4, 0.5, 0.6));
    roundtrip_pod(&StaLorentzBoost::from_velocity(0.2, 0.0, 0.0));
    roundtrip_pod(&StaSpinor::zero());
    roundtrip_pod(&Quaternion::from_axis_angle(&[0.0, 1.0, 0.0], 0.5));
    roundtrip_pod(&DualQuaternion::identity());
    roundtrip_pod(&PlanarRotor::from_angle(0.75));
    roundtrip_pod(&Universal64Accumulator::from_lanes([1.0; 16]));
    roundtrip_pod(&Universal64Chunk::default());
    roundtrip_pod(&SoABatch16::zero());
    roundtrip_pod(&SoAPgaMotorBatch16::identity());
    roundtrip_pod(&CkMultivector3D::e1());
    roundtrip_pod(&E8LatticeCodebook::new());
    roundtrip_pod(&Clifford3BitWord64(0x1234_5678_9ABC_DEF0));
    roundtrip_pod(&Clifford3BitCacheLine64::pack_128(&[0.25; 128]));
    roundtrip_pod(&Clifford3G64Pair128::pack_128_refined(&[0.25; 128]));
    roundtrip_pod(&Clifford4Dp4aPair128::pack_128_refined(&[0.25; 128]));
    roundtrip_pod(&E8Dp4aPair128::pack_128_refined(&[0.25; 128]));
    roundtrip_pod(&TurboQuantBlock32::pack(&[0.25; 32]));
    roundtrip_pod(&TurboQuantBlock64::pack_64(&[0.25; 64]));
    roundtrip_pod(&TurboQuantCacheLine64::pack_64(&[0.25; 64]));
    roundtrip_pod(&KvQ8Block64::pack_64(&[0.25; 64]));

    roundtrip_pod(&RopePushConstants::new(1, 4, 64, 10000.0, true));
    roundtrip_pod(&SiluMulPushConstants::new(128));
    roundtrip_pod(&RmsNormPushConstants::new(128, 1e-5, 0));
    roundtrip_pod(&VecAddPushConstants::new(128));
    roundtrip_pod(&PgaTransformPushConstants::new(8, &PgaMotor::identity()));
    roundtrip_pod(&CgaTransformPushConstants::dilation(8, 2.0));
    roundtrip_pod(&GaCl3BatchPushConstants::new(8, 0));
    roundtrip_pod(&PoincareBatchPushConstants::new(8, 0, [0.0; 3], 1.0));
}

#[test]
fn test_dyadic_walsh_versor_exposes_seed() {
    let v = DyadicWalshVersor::new(128, 0xCAFE_BABE_1234_5678);
    assert_eq!(v.seed(), 0xCAFE_BABE_1234_5678);
    assert_eq!(v.sign_xor_masks().len(), 128);
}
