// ============================================================================
// VERSORC-MATH: FIELD-REPORT ISSUE REGRESSION TESTS (ISSUE-001..003)
// License: Apache-2.0
// ============================================================================

use versorc_math::kernels::{
    cpu_supports_avx2, cpu_supports_avx2_fma, dot_clifford_3bit_cache_line_auto,
    dot_clifford_3bit_word_auto, matvec_clifford_3bit_auto,
    matvec_clifford_3bit_bytes_prerotated_auto, matvec_clifford_3bit_prerotated_auto,
    matvec_clifford_3bit_with_scratch_auto,
};
use versorc_math::prelude::*;

#[test]
fn test_issue001_safe_auto_dispatch_matches_scalar_on_any_cpu() {
    // Verifies that *_auto entrypoints run safely on both AVX2 and non-AVX2 hosts (e.g. Bay Trail).
    let _has_avx2 = cpu_supports_avx2();
    let _has_fma = cpu_supports_avx2_fma();

    let w_block: [f32; 16] = [
        0.1, -0.4, 0.25, 0.8, -0.3, 0.15, 0.05, -0.6, 0.2, 0.7, -0.1, 0.45, -0.2, 0.35, -0.5, 0.9,
    ];
    let x_block: [f32; 16] = [
        1.0, 0.5, -0.2, 0.3, 0.8, -0.4, 0.2, 0.1, -0.6, 0.9, 0.4, -0.5, 0.7, 0.2, -0.3, 0.6,
    ];
    let word = Clifford3BitWord64::pack_least_squares(&w_block);
    let scalar_word = word.dot_with_slice(&x_block);
    let auto_word = dot_clifford_3bit_word_auto(word, &x_block);
    assert!(
        (scalar_word - auto_word).abs() < 1e-5,
        "dot_clifford_3bit_word_auto diverged from scalar: {auto_word} vs {scalar_word}"
    );

    let mut w_line = [0.0f32; 128];
    let mut x_line = [0.0f32; 128];
    for i in 0..128 {
        w_line[i] = ((i as f32) * 0.23).sin() * 0.9 - 0.15;
        x_line[i] = ((i as f32) * 0.17 + 0.5).cos() * 1.1;
    }
    let line = Clifford3BitCacheLine64::pack_128(&w_line);
    let scalar_line = line.dot_128(&x_line);
    let auto_line = dot_clifford_3bit_cache_line_auto(&line, &x_line);
    assert!(
        (scalar_line - auto_line).abs() < 1e-4,
        "dot_clifford_3bit_cache_line_auto diverged from scalar: {auto_line} vs {scalar_line}"
    );

    let rows = 3usize;
    let cols = 128usize;
    let mut weights = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            weights[r * cols + c] = (((r * cols + c) as f32) * 0.19).sin() * 0.8;
        }
    }
    let versor = DyadicWalshVersor::new(cols, 42);
    let raw_x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.31).cos() * 0.7).collect();
    let mut x_rot = raw_x.clone();
    versor.apply_in_place(&mut x_rot);

    let mut lines = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_slice: &[f32; 128] = weights[r * cols..(r + 1) * cols].try_into().unwrap();
        lines.push(Clifford3BitCacheLine64::pack_128(row_slice));
    }
    let bytes = Clifford3BitCacheLine64::slice_to_le_bytes(&lines);

    let mut out_a = vec![0.0f32; rows];
    let mut out_b = vec![0.0f32; rows];
    let mut out_c = vec![0.0f32; rows];
    let mut out_d = vec![0.0f32; rows];
    let mut scratch = vec![0.0f32; cols];

    matvec_clifford_3bit_prerotated_auto(&lines, rows, cols, &x_rot, &mut out_a);
    matvec_clifford_3bit_bytes_prerotated_auto(&bytes, rows, cols, &x_rot, &mut out_b);
    matvec_clifford_3bit_with_scratch_auto(
        &lines,
        rows,
        cols,
        &raw_x,
        &mut out_c,
        &versor,
        &mut scratch,
    );
    matvec_clifford_3bit_auto(&lines, rows, cols, &raw_x, &mut out_d, &versor);

    let x_rot_arr: &[f32; 128] = x_rot.as_slice().try_into().unwrap();
    for r in 0..rows {
        let scalar_ref = lines[r].dot_128(x_rot_arr);
        assert!((out_a[r] - scalar_ref).abs() < 1e-4);
        assert!((out_b[r] - scalar_ref).abs() < 1e-4);
        assert!((out_c[r] - scalar_ref).abs() < 1e-4);
        assert!((out_d[r] - scalar_ref).abs() < 1e-4);
    }
}

#[test]
fn test_issue002_poincare_zero_alloc_batch_keys_mobius2d_and_nan_safety() {
    let anchor = [0.25f32, 0.35];
    let anchor_pt = PoincarePoint::new(anchor.to_vec());

    let coords_2d: Vec<[f32; 2]> = (0..128)
        .map(|i| {
            let a = (i as f32) * 0.049;
            [0.65 * a.cos(), 0.65 * a.sin()]
        })
        .collect();

    // 1. Batch key helper (Vec & zero-alloc _into & flat_into) matches per-point key bit-for-bit
    let batch_keys = PoincarePoint::hyperbolic_distance_key_batch(&anchor, &coords_2d);
    let mut into_keys = vec![0.0f32; coords_2d.len()];
    PoincarePoint::hyperbolic_distance_key_batch_into(&anchor, &coords_2d, &mut into_keys);

    let flat: Vec<f32> = coords_2d.iter().flat_map(|c| c.iter().copied()).collect();
    let mut flat_keys = vec![0.0f32; coords_2d.len()];
    PoincarePoint::hyperbolic_distance_key_flat_into(&anchor, &flat, &mut flat_keys);

    for (i, c) in coords_2d.iter().enumerate() {
        let single = anchor_pt.hyperbolic_distance_key(&PoincarePoint::new(c.to_vec()));
        assert_eq!(batch_keys[i], single);
        assert_eq!(into_keys[i], single);
        assert_eq!(flat_keys[i], single);
    }

    // Also verify ranking monotonicity vs exact geodesic_distance
    let mut ranked: Vec<(f32, usize)> = batch_keys
        .iter()
        .copied()
        .enumerate()
        .map(|(i, k)| (k, i))
        .collect();
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut geo_ranked: Vec<(f32, usize)> = coords_2d
        .iter()
        .enumerate()
        .map(|(i, c)| {
            (
                anchor_pt.geodesic_distance(&PoincarePoint::new(c.to_vec())),
                i,
            )
        })
        .collect();
    geo_ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    assert_eq!(ranked[0].1, geo_ranked[0].1);
    assert_eq!(ranked[1].1, geo_ranked[1].1);

    // 2. Non-finite NaN coordinates must yield f32::INFINITY (sortable, never NaN or 0.0)
    let with_nan = [[0.25f32, 0.35], [f32::NAN, 0.1], [0.9, -0.1]];
    let nan_keys = PoincarePoint::hyperbolic_distance_key_batch(&anchor, &with_nan);
    assert!(nan_keys[0].abs() < 1e-7);
    assert!(nan_keys[1].is_infinite() && nan_keys[1].is_sign_positive());
    assert!(nan_keys[2].is_finite() && nan_keys[2] > 0.0);
    // Must sort cleanly without partial_cmp().unwrap() panicking
    let mut sort_check = nan_keys.clone();
    sort_check.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(sort_check[2].is_infinite());

    let p_nan = PoincarePoint {
        coords: vec![f32::NAN, 0.1],
    };
    assert!(anchor_pt.geodesic_distance(&p_nan).is_infinite());

    // Inf coordinates must project inside unit ball without producing NaN (inf * 0.0 guard)
    let p_inf = PoincarePoint::new(vec![f32::INFINITY, 3.0]);
    assert!(p_inf.coords[0].is_finite() && p_inf.coords[1].is_finite());
    assert!(p_inf.norm() < 1.0);

    // 3. Zero-alloc mobius_add_2d matches PoincarePoint::mobius_add
    let u = [0.35f32, -0.22];
    let v = [-0.14f32, 0.19];
    let r2d = PoincarePoint::mobius_add_2d(u, v);
    let rpt = PoincarePoint::new(u.to_vec()).mobius_add(&PoincarePoint::new(v.to_vec()));
    assert!((r2d[0] - rpt.coords[0]).abs() < 1e-7);
    assert!((r2d[1] - rpt.coords[1]).abs() < 1e-7);
}

#[cfg(feature = "serde")]
mod serde_tests {
    use core::fmt;
    use serde::de::{self, Deserializer};
    use serde::ser::{self, Serializer};
    use versorc_math::serde_interop::{
        de_f32_nan_or_null, de_vec_f32_nan_or_null, ser_f32_nan_as_null, ser_vec_f32_nan_as_null,
    };

    #[derive(Debug, Clone)]
    struct OptF32Deserializer(Option<f32>);

    #[derive(Debug)]
    struct SimpleErr;

    impl fmt::Display for SimpleErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("serde test error")
        }
    }

    impl std::error::Error for SimpleErr {}
    impl de::Error for SimpleErr {
        fn custom<T: fmt::Display>(_msg: T) -> Self {
            SimpleErr
        }
    }
    impl ser::Error for SimpleErr {
        fn custom<T: fmt::Display>(_msg: T) -> Self {
            SimpleErr
        }
    }

    impl<'de> de::IntoDeserializer<'de, SimpleErr> for OptF32Deserializer {
        type Deserializer = Self;

        fn into_deserializer(self) -> Self::Deserializer {
            self
        }
    }

    impl<'de> Deserializer<'de> for OptF32Deserializer {
        type Error = SimpleErr;

        fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.deserialize_option(visitor)
        }

        fn deserialize_option<V: de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.0 {
                Some(v) => visitor.visit_some(F32ValDe(v)),
                None => visitor.visit_none(),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
            unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
        }
    }

    struct F32ValDe(f32);
    impl<'de> Deserializer<'de> for F32ValDe {
        type Error = SimpleErr;
        fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            visitor.visit_f32(self.0)
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
            option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
        }
    }

    struct CaptureSerializer(Vec<Option<f32>>);

    impl Serializer for &mut CaptureSerializer {
        type Ok = ();
        type Error = SimpleErr;
        type SerializeSeq = Self;
        type SerializeTuple = ser::Impossible<(), SimpleErr>;
        type SerializeTupleStruct = ser::Impossible<(), SimpleErr>;
        type SerializeTupleVariant = ser::Impossible<(), SimpleErr>;
        type SerializeMap = ser::Impossible<(), SimpleErr>;
        type SerializeStruct = ser::Impossible<(), SimpleErr>;
        type SerializeStructVariant = ser::Impossible<(), SimpleErr>;

        fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
            self.0.push(Some(v));
            Ok(())
        }
        fn serialize_none(self) -> Result<(), Self::Error> {
            self.0.push(None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + serde::Serialize>(
            self,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(self)
        }
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Ok(self)
        }
        fn serialize_bool(self, _v: bool) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_u32(self, _v: u32) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_u64(self, _v: u64) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_f64(self, _v: f64) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_str(self, _v: &str) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_unit(self) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_unit_struct(self, _n: &'static str) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_unit_variant(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
        ) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
            self,
            _n: &'static str,
            _v: &T,
        ) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
            _val: &T,
        ) -> Result<(), Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_tuple(self, _l: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_tuple_struct(
            self,
            _n: &'static str,
            _l: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_tuple_variant(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
            _l: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_map(self, _l: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_struct(
            self,
            _n: &'static str,
            _l: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            Err(SimpleErr)
        }
        fn serialize_struct_variant(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
            _l: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            Err(SimpleErr)
        }
    }

    impl ser::SerializeSeq for &mut CaptureSerializer {
        type Ok = ();
        type Error = SimpleErr;
        fn serialize_element<T: ?Sized + serde::Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    #[test]
    fn test_issue003_serde_nan_null_interop_and_derives() {
        let null_val = de_f32_nan_or_null(OptF32Deserializer(None)).unwrap();
        assert!(null_val.is_nan());

        let finite_val = de_f32_nan_or_null(OptF32Deserializer(Some(0.42))).unwrap();
        assert!((finite_val - 0.42).abs() < 1e-7);

        let mut cap = CaptureSerializer(Vec::new());
        ser_f32_nan_as_null(&f32::NAN, &mut cap).unwrap();
        ser_f32_nan_as_null(&0.42, &mut cap).unwrap();
        assert_eq!(cap.0, vec![None, Some(0.42)]);

        let mut seq_cap = CaptureSerializer(Vec::new());
        ser_vec_f32_nan_as_null(&[0.25, f32::NAN, -0.5], &mut seq_cap).unwrap();
        assert_eq!(seq_cap.0, vec![Some(0.25), None, Some(-0.5)]);

        let seq_vals = de_vec_f32_nan_or_null(de::value::SeqDeserializer::new(
            vec![
                OptF32Deserializer(Some(0.25)),
                OptF32Deserializer(None),
                OptF32Deserializer(Some(-0.5)),
            ]
            .into_iter(),
        ))
        .unwrap();
        assert_eq!(seq_vals.len(), 3);
        assert!((seq_vals[0] - 0.25).abs() < 1e-7);
        assert!(seq_vals[1].is_nan());
        assert!((seq_vals[2] - (-0.5)).abs() < 1e-7);
    }
}
