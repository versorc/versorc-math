// ============================================================================
// VERSORC-MATH: SERDE INTEROP HELPERS (JSON `null` <-> `f32::NAN`)
// License: Apache-2.0
//
// Resolves standard JSON serialization gaps where missing floating-point data
// (such as AADR coordinates or IEEE 754 NaN values) arrives as JSON `null`,
// causing default `f32` deserialization to fail.
// ============================================================================

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Deserializes a JSON `number` or `null` into `f32`, mapping `null` to `f32::NAN`.
///
/// Usage:
/// ```ignore
/// #[derive(Deserialize)]
/// struct Node {
///     #[serde(deserialize_with = "versorc_math::serde_interop::de_f32_nan_or_null")]
///     coord: f32,
/// }
/// ```
#[inline]
pub fn de_f32_nan_or_null<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<f32>::deserialize(deserializer).map(|opt| opt.unwrap_or(f32::NAN))
}

/// Serializes a finite `f32` as a JSON number and non-finite values (`NaN`/`Inf`) as `null`.
#[inline]
pub fn ser_f32_nan_as_null<S>(value: &f32, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    if value.is_finite() {
        value.serialize(serializer)
    } else {
        serializer.serialize_none()
    }
}

/// Deserializes a sequence of JSON `number | null` values into `Vec<f32>` (`null` -> `f32::NAN`).
#[inline]
pub fn de_vec_f32_nan_or_null<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = Vec::<Option<f32>>::deserialize(deserializer)?;
    Ok(raw.into_iter().map(|v| v.unwrap_or(f32::NAN)).collect())
}

/// Serializes `&[f32]` mapping non-finite elements (`NaN`/`Inf`) to `null`.
#[inline]
pub fn ser_vec_f32_nan_as_null<S>(values: &[f32], serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(values.len()))?;
    for v in values {
        if v.is_finite() {
            seq.serialize_element(v)?;
        } else {
            seq.serialize_element(&Option::<f32>::None)?;
        }
    }
    seq.end()
}
