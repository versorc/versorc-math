// ============================================================================
// VERSORC-MATH: DYADIC VERSORS & FAST WALSH-HADAMARD TRANSFORM (FWHT)
// License: Apache-2.0
//
// Fast Walsh-Hadamard Transform in O(N log N) additions/subtractions with
// Rademacher sign scramblers S in {-1, +1}^N.
// Orthonormally smears activation and weight outliers into an isotropic
// distribution with exact isometry:
// R = (1 / sqrt(N)) * H_N * S
// R^T * R = I
// ============================================================================

use super::VersorAction;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Dyadic Walsh-Hadamard Versor with Rademacher sign scrambling.
#[derive(Debug, Clone)]
pub struct DyadicWalshVersor {
    dim: usize,
    block_size: usize,
    seed: u64,
    rademacher_signs: Vec<f32>,
    sign_xor_masks: Vec<u32>,
    norm_factor: f32,
}

impl DyadicWalshVersor {
    /// Constructs a dyadic versor for dimension `dim`.
    /// Operates in block-diagonal Walsh-Hadamard blocks if `dim` is not a power of 2.
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(dim > 0, "DyadicWalshVersor dimension must be non-zero");
        let block_size = if dim.is_power_of_two() {
            dim
        } else {
            let mut b = 256;
            while b >= 64 {
                if dim.is_multiple_of(b) {
                    break;
                }
                b /= 2;
            }
            assert!(
                b >= 64 && dim.is_multiple_of(b),
                "Dimension {} must be divisible by at least 64",
                dim
            );
            b
        };

        let mut signs = Vec::with_capacity(dim);
        let mut sign_xor_masks = Vec::with_capacity(dim);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..dim {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bit = (state >> 33) & 1;
            if bit == 0 {
                signs.push(1.0f32);
                sign_xor_masks.push(0x0000_0000u32);
            } else {
                signs.push(-1.0f32);
                sign_xor_masks.push(0x8000_0000u32);
            }
        }

        let norm_factor = 1.0 / (block_size as f32).sqrt();

        Self {
            dim,
            block_size,
            seed,
            rademacher_signs: signs,
            sign_xor_masks,
            norm_factor,
        }
    }

    #[inline(always)]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    #[inline(always)]
    pub fn sign_xor_masks(&self) -> &[u32] {
        &self.sign_xor_masks
    }

    #[inline(always)]
    pub fn dimension(&self) -> usize {
        self.dim
    }

    #[inline(always)]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Evaluates the Fast Walsh-Hadamard Transform (FWHT) in O(N log N) in-place.
    pub fn fwht_in_place(data: &mut [f32]) {
        let n = data.len();
        assert!(n.is_power_of_two(), "Slice length must be a power of 2");

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && n >= 8 {
                unsafe {
                    Self::fwht_avx2(data);
                    return;
                }
            }
        }

        Self::fwht_scalar(data);
    }

    /// Scalar reference FWHT.
    #[inline]
    pub fn fwht_scalar(data: &mut [f32]) {
        let n = data.len();
        assert!(n.is_power_of_two(), "Slice length must be a power of 2");
        let mut h = 1;
        while h < n {
            for i in (0..n).step_by(h * 2) {
                for j in i..i + h {
                    let u = data[j];
                    let v = data[j + h];
                    data[j] = u + v;
                    data[j + h] = u - v;
                }
            }
            h *= 2;
        }
    }

    /// Performs the 3 intra-register Walsh-Hadamard butterfly stages (`h = 1, 2, 4`) on an 8-float YMM register.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn fwht8_in_register_avx2(v: __m256) -> __m256 {
        let sign_h1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        let sign_h2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
        let sign_h4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);

        // Stage h = 1: swap adjacent pairs (0<->1, 2<->3, 4<->5, 6<->7)
        let p1 = _mm256_permute_ps(v, 0b10_11_00_01);
        let v1 = _mm256_add_ps(_mm256_mul_ps(v, sign_h1), p1);

        // Stage h = 2: swap pairs of 2 ((0,1)<->(2,3), (4,5)<->(6,7))
        let p2 = _mm256_permute_ps(v1, 0b01_00_11_10);
        let v2 = _mm256_add_ps(_mm256_mul_ps(v1, sign_h2), p2);

        // Stage h = 4: swap 128-bit lanes ((0..3)<->(4..7))
        let p4 = _mm256_permute2f128_ps(v2, v2, 0x01);
        _mm256_add_ps(_mm256_mul_ps(v2, sign_h4), p4)
    }

    /// AVX2-accelerated in-place FWHT with in-register `h = 1, 2, 4` butterflies and radix-4/8 register blocking.
    ///
    /// # Safety
    /// Caller must ensure the host CPU supports AVX2 instructions (`is_x86_feature_detected!("avx2")`)
    /// and that `data.len()` is a power of 2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn fwht_avx2(data: &mut [f32]) {
        let n = data.len();
        if n < 8 {
            Self::fwht_scalar(data);
            return;
        }

        // Fast-path: Fuse h = 1, 2, 4, 8, 16, 32, 64 entirely in the 16 YMM registers for each 128-element chunk
        if n >= 128 {
            let ptr = data.as_mut_ptr();
            let mut base = 0;
            while base < n {
                let p = ptr.add(base);
                let mut r0 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p));
                let mut r1 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(8)));
                let mut r2 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(16)));
                let mut r3 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(24)));
                let mut r4 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(32)));
                let mut r5 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(40)));
                let mut r6 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(48)));
                let mut r7 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(56)));
                let mut r8 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(64)));
                let mut r9 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(72)));
                let mut r10 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(80)));
                let mut r11 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(88)));
                let mut r12 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(96)));
                let mut r13 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(104)));
                let mut r14 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(112)));
                let mut r15 = Self::fwht8_in_register_avx2(_mm256_loadu_ps(p.add(120)));

                // Stage h = 8 (pairs (2k, 2k+1))
                macro_rules! bfly {
                    ($a:ident, $b:ident) => {
                        let sum = _mm256_add_ps($a, $b);
                        let dif = _mm256_sub_ps($a, $b);
                        $a = sum;
                        $b = dif;
                    };
                }
                bfly!(r0, r1);
                bfly!(r2, r3);
                bfly!(r4, r5);
                bfly!(r6, r7);
                bfly!(r8, r9);
                bfly!(r10, r11);
                bfly!(r12, r13);
                bfly!(r14, r15);

                // Stage h = 16
                bfly!(r0, r2);
                bfly!(r1, r3);
                bfly!(r4, r6);
                bfly!(r5, r7);
                bfly!(r8, r10);
                bfly!(r9, r11);
                bfly!(r12, r14);
                bfly!(r13, r15);

                // Stage h = 32
                bfly!(r0, r4);
                bfly!(r1, r5);
                bfly!(r2, r6);
                bfly!(r3, r7);
                bfly!(r8, r12);
                bfly!(r9, r13);
                bfly!(r10, r14);
                bfly!(r11, r15);

                // Stage h = 64
                bfly!(r0, r8);
                bfly!(r1, r9);
                bfly!(r2, r10);
                bfly!(r3, r11);
                bfly!(r4, r12);
                bfly!(r5, r13);
                bfly!(r6, r14);
                bfly!(r7, r15);

                _mm256_storeu_ps(p, r0);
                _mm256_storeu_ps(p.add(8), r1);
                _mm256_storeu_ps(p.add(16), r2);
                _mm256_storeu_ps(p.add(24), r3);
                _mm256_storeu_ps(p.add(32), r4);
                _mm256_storeu_ps(p.add(40), r5);
                _mm256_storeu_ps(p.add(48), r6);
                _mm256_storeu_ps(p.add(56), r7);
                _mm256_storeu_ps(p.add(64), r8);
                _mm256_storeu_ps(p.add(72), r9);
                _mm256_storeu_ps(p.add(80), r10);
                _mm256_storeu_ps(p.add(88), r11);
                _mm256_storeu_ps(p.add(96), r12);
                _mm256_storeu_ps(p.add(104), r13);
                _mm256_storeu_ps(p.add(112), r14);
                _mm256_storeu_ps(p.add(120), r15);

                base += 128;
            }

            let mut h = 128;
            while h < n {
                let mut i = 0;
                while i < n {
                    let mut j = 0;
                    while j + 32 <= h {
                        let pu0 = ptr.add(i + j);
                        let pv0 = ptr.add(i + j + h);
                        let u0 = _mm256_loadu_ps(pu0);
                        let v0 = _mm256_loadu_ps(pv0);
                        let u1 = _mm256_loadu_ps(pu0.add(8));
                        let v1 = _mm256_loadu_ps(pv0.add(8));
                        let u2 = _mm256_loadu_ps(pu0.add(16));
                        let v2 = _mm256_loadu_ps(pv0.add(16));
                        let u3 = _mm256_loadu_ps(pu0.add(24));
                        let v3 = _mm256_loadu_ps(pv0.add(24));
                        _mm256_storeu_ps(pu0, _mm256_add_ps(u0, v0));
                        _mm256_storeu_ps(pv0, _mm256_sub_ps(u0, v0));
                        _mm256_storeu_ps(pu0.add(8), _mm256_add_ps(u1, v1));
                        _mm256_storeu_ps(pv0.add(8), _mm256_sub_ps(u1, v1));
                        _mm256_storeu_ps(pu0.add(16), _mm256_add_ps(u2, v2));
                        _mm256_storeu_ps(pv0.add(16), _mm256_sub_ps(u2, v2));
                        _mm256_storeu_ps(pu0.add(24), _mm256_add_ps(u3, v3));
                        _mm256_storeu_ps(pv0.add(24), _mm256_sub_ps(u3, v3));
                        j += 32;
                    }
                    while j + 8 <= h {
                        let ptr_u = ptr.add(i + j);
                        let ptr_v = ptr.add(i + j + h);
                        let u = _mm256_loadu_ps(ptr_u);
                        let v = _mm256_loadu_ps(ptr_v);
                        _mm256_storeu_ps(ptr_u, _mm256_add_ps(u, v));
                        _mm256_storeu_ps(ptr_v, _mm256_sub_ps(u, v));
                        j += 8;
                    }
                    i += h * 2;
                }
                h *= 2;
            }
            return;
        }

        // General power-of-two path for 8 <= n <= 64
        let ptr = data.as_mut_ptr();
        let mut k = 0;
        while k < n {
            let v = _mm256_loadu_ps(ptr.add(k));
            _mm256_storeu_ps(ptr.add(k), Self::fwht8_in_register_avx2(v));
            k += 8;
        }

        let mut h = 8;
        while h < n {
            let mut i = 0;
            while i < n {
                let mut j = 0;
                while j + 8 <= h {
                    let ptr_u = ptr.add(i + j);
                    let ptr_v = ptr.add(i + j + h);
                    let u = _mm256_loadu_ps(ptr_u);
                    let v = _mm256_loadu_ps(ptr_v);
                    _mm256_storeu_ps(ptr_u, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(ptr_v, _mm256_sub_ps(u, v));
                    j += 8;
                }
                i += h * 2;
            }
            h *= 2;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_in_place_avx2(&self, x: &mut [f32]) {
        let n = self.dim;
        let x_ptr = x.as_mut_ptr();
        let m_ptr = self.sign_xor_masks.as_ptr();
        let v_norm = _mm256_set1_ps(self.norm_factor);

        // If block_size == 128, fuse sign flip + 7-stage FWHT-128 + norm_factor in a single pass!
        if self.block_size == 128 {
            let mut base = 0;
            while base < n {
                let p = x_ptr.add(base);
                let mp = m_ptr.add(base) as *const __m256i;

                macro_rules! load_signed_fwht8 {
                    ($off_fl:expr, $off_vec:expr) => {{
                        let xv = _mm256_loadu_ps(p.add($off_fl));
                        let mv = _mm256_castsi256_ps(_mm256_loadu_si256(mp.add($off_vec)));
                        Self::fwht8_in_register_avx2(_mm256_xor_ps(xv, mv))
                    }};
                }

                let mut r0 = load_signed_fwht8!(0, 0);
                let mut r1 = load_signed_fwht8!(8, 1);
                let mut r2 = load_signed_fwht8!(16, 2);
                let mut r3 = load_signed_fwht8!(24, 3);
                let mut r4 = load_signed_fwht8!(32, 4);
                let mut r5 = load_signed_fwht8!(40, 5);
                let mut r6 = load_signed_fwht8!(48, 6);
                let mut r7 = load_signed_fwht8!(56, 7);
                let mut r8 = load_signed_fwht8!(64, 8);
                let mut r9 = load_signed_fwht8!(72, 9);
                let mut r10 = load_signed_fwht8!(80, 10);
                let mut r11 = load_signed_fwht8!(88, 11);
                let mut r12 = load_signed_fwht8!(96, 12);
                let mut r13 = load_signed_fwht8!(104, 13);
                let mut r14 = load_signed_fwht8!(112, 14);
                let mut r15 = load_signed_fwht8!(120, 15);

                macro_rules! bfly {
                    ($a:ident, $b:ident) => {
                        let sum = _mm256_add_ps($a, $b);
                        let dif = _mm256_sub_ps($a, $b);
                        $a = sum;
                        $b = dif;
                    };
                }
                bfly!(r0, r1);
                bfly!(r2, r3);
                bfly!(r4, r5);
                bfly!(r6, r7);
                bfly!(r8, r9);
                bfly!(r10, r11);
                bfly!(r12, r13);
                bfly!(r14, r15);

                bfly!(r0, r2);
                bfly!(r1, r3);
                bfly!(r4, r6);
                bfly!(r5, r7);
                bfly!(r8, r10);
                bfly!(r9, r11);
                bfly!(r12, r14);
                bfly!(r13, r15);

                bfly!(r0, r4);
                bfly!(r1, r5);
                bfly!(r2, r6);
                bfly!(r3, r7);
                bfly!(r8, r12);
                bfly!(r9, r13);
                bfly!(r10, r14);
                bfly!(r11, r15);

                bfly!(r0, r8);
                bfly!(r1, r9);
                bfly!(r2, r10);
                bfly!(r3, r11);
                bfly!(r4, r12);
                bfly!(r5, r13);
                bfly!(r6, r14);
                bfly!(r7, r15);

                _mm256_storeu_ps(p, _mm256_mul_ps(r0, v_norm));
                _mm256_storeu_ps(p.add(8), _mm256_mul_ps(r1, v_norm));
                _mm256_storeu_ps(p.add(16), _mm256_mul_ps(r2, v_norm));
                _mm256_storeu_ps(p.add(24), _mm256_mul_ps(r3, v_norm));
                _mm256_storeu_ps(p.add(32), _mm256_mul_ps(r4, v_norm));
                _mm256_storeu_ps(p.add(40), _mm256_mul_ps(r5, v_norm));
                _mm256_storeu_ps(p.add(48), _mm256_mul_ps(r6, v_norm));
                _mm256_storeu_ps(p.add(56), _mm256_mul_ps(r7, v_norm));
                _mm256_storeu_ps(p.add(64), _mm256_mul_ps(r8, v_norm));
                _mm256_storeu_ps(p.add(72), _mm256_mul_ps(r9, v_norm));
                _mm256_storeu_ps(p.add(80), _mm256_mul_ps(r10, v_norm));
                _mm256_storeu_ps(p.add(88), _mm256_mul_ps(r11, v_norm));
                _mm256_storeu_ps(p.add(96), _mm256_mul_ps(r12, v_norm));
                _mm256_storeu_ps(p.add(104), _mm256_mul_ps(r13, v_norm));
                _mm256_storeu_ps(p.add(112), _mm256_mul_ps(r14, v_norm));
                _mm256_storeu_ps(p.add(120), _mm256_mul_ps(r15, v_norm));

                base += 128;
            }
            return;
        }

        // Vectorized Rademacher sign XOR
        let mut idx = 0;
        while idx + 8 <= n {
            let xv = _mm256_loadu_ps(x_ptr.add(idx));
            let mv = _mm256_castsi256_ps(_mm256_loadu_si256(m_ptr.add(idx) as *const __m256i));
            _mm256_storeu_ps(x_ptr.add(idx), _mm256_xor_ps(xv, mv));
            idx += 8;
        }
        while idx < n {
            *x_ptr.add(idx) *= self.rademacher_signs[idx];
            idx += 1;
        }

        for chunk in x.chunks_exact_mut(self.block_size) {
            Self::fwht_avx2(chunk);
            let c_ptr = chunk.as_mut_ptr();
            let mut k = 0;
            while k + 8 <= self.block_size {
                let cv = _mm256_loadu_ps(c_ptr.add(k));
                _mm256_storeu_ps(c_ptr.add(k), _mm256_mul_ps(cv, v_norm));
                k += 8;
            }
        }
    }

    /// Applies the full randomized dyadic versor rotation in-place:
    /// x = (1 / sqrt(N)) * H_N * (S * x)
    pub fn apply_in_place(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice dimension mismatch");

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && self.block_size >= 8 {
                unsafe {
                    self.apply_in_place_avx2(x);
                }
                return;
            }
        }

        // 1. Pointwise Rademacher sign multiplication
        for (val, &sign) in x.iter_mut().zip(&self.rademacher_signs) {
            *val *= sign;
        }

        // 2. Block-wise Walsh-Hadamard transforms
        for chunk in x.chunks_exact_mut(self.block_size) {
            Self::fwht_in_place(chunk);
            for val in chunk.iter_mut() {
                *val *= self.norm_factor;
            }
        }
    }

    /// Inverts the randomized dyadic versor rotation in-place:
    /// Since R is an orthonormal isometry (R^T * R = I), R^-1 = S * (1 / sqrt(N)) * H_N.
    pub fn invert_in_place(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice dimension mismatch");

        // 1. Block-wise Walsh-Hadamard transforms (H_N is symmetric: H_N^T = H_N)
        for chunk in x.chunks_exact_mut(self.block_size) {
            Self::fwht_in_place(chunk);
            for val in chunk.iter_mut() {
                *val *= self.norm_factor;
            }
        }

        // 2. Pointwise Rademacher sign multiplication (S^-1 = S since s_i in {-1, +1})
        for (val, &sign) in x.iter_mut().zip(&self.rademacher_signs) {
            *val *= sign;
        }
    }
}

impl VersorAction<[f32]> for DyadicWalshVersor {
    #[inline]
    fn transform_in_place(&self, target: &mut [f32]) {
        self.apply_in_place(target);
    }
}
