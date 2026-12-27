//! Experimental exact-code Q5_0 unpack. Never selected by production dispatch.
//! Compare the bit-exact gate first, then the release-only timing diagnostic.

use super::*;
use std::hint::black_box;

#[target_feature(enable = "avx2,fma")]
unsafe fn candidate(out: &mut [f32], weights: &[u8], x: &[f32]) {
    assert!(!x.is_empty() && x.len().is_multiple_of(32));
    let blocks = x.len() / 32;
    let stride = blocks.checked_mul(GGUF_Q5_0_BYTES).unwrap();
    assert_eq!(weights.len(), out.len().checked_mul(stride).unwrap());
    // Each half has two high-bit bytes corresponding to two sets of eight lanes.
    let low_indices = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let high_indices = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    let mask_lo = _mm_set1_epi8(15);
    let sign_nibble = _mm_set1_epi8(-16);
    let zero = _mm_setzero_si128();
    for (row, slot) in weights.chunks_exact(stride).zip(out) {
        let mut total = _mm256_setzero_ps();
        for (i, (block, activation)) in row
            .as_chunks::<GGUF_Q5_0_BYTES>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0)
            .enumerate()
        {
            if let Some(next) = row.get((i + 1) * GGUF_Q5_0_BYTES) {
                // SAFETY: next points to the first byte of a complete next block.
                _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(next).cast());
            }
            let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let high = _mm_cvtsi32_si128(i32::from_le_bytes(block[2..6].try_into().unwrap()));
            // SAFETY: Q5_0 block has exactly 16 nibble bytes starting at offset 6.
            let packed = unsafe { _mm_loadu_si128(block[6..].as_ptr().cast()) };
            let low_signs = _mm_and_si128(
                sign_nibble,
                _mm_cmpeq_epi8(
                    _mm_and_si128(_mm_shuffle_epi8(high, low_indices), bits),
                    zero,
                ),
            );
            let high_signs = _mm_and_si128(
                sign_nibble,
                _mm_cmpeq_epi8(
                    _mm_and_si128(_mm_shuffle_epi8(high, high_indices), bits),
                    zero,
                ),
            );
            let l = _mm_or_si128(_mm_and_si128(packed, mask_lo), low_signs);
            let h = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo),
                high_signs,
            );
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l, 8)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h, 8)));
            // SAFETY: activation is exactly 32 contiguous f32s; four 8-wide loads.
            let (x0, x1, x2, x3) = unsafe {
                (
                    _mm256_loadu_ps(activation.as_ptr()),
                    _mm256_loadu_ps(activation[8..].as_ptr()),
                    _mm256_loadu_ps(activation[16..].as_ptr()),
                    _mm256_loadu_ps(activation[24..].as_ptr()),
                )
            };
            let part = _mm256_mul_ps(q0, x0);
            let part = _mm256_fmadd_ps(q1, x1, part);
            let part = _mm256_fmadd_ps(q2, x2, part);
            let part = _mm256_fmadd_ps(q3, x3, part);
            total = _mm256_fmadd_ps(part, _mm256_set1_ps(scale), total);
        }
        // SAFETY: AVX2 is required by the enclosing kernel.
        *slot = unsafe { hsum256_ps(total) };
    }
}

fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

fn make_data(rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = vec![0; rows * (k / 32) * GGUF_Q5_0_BYTES];
    let mut state = 0x93d9_feb1_u32;
    for (b, block) in bytes
        .as_chunks_mut::<GGUF_Q5_0_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let scale = [0x2d85u16, 0xac8c, 0x3271, 0x83a1][b % 4].to_le_bytes();
        block[..2].copy_from_slice(&scale);
        for dst in &mut block[2..] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *dst = state as u8;
        }
    }
    let x = (0..k).map(|i| ((i % 83) as f32 - 41.0) * 0.04371).collect();
    (bytes, x)
}

#[test]
fn s2_q5_shuffle_guarantees_split_half_signed_codes_and_dot_order() {
    if !available() {
        return;
    }
    let mut block = [0u8; GGUF_Q5_0_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // scale 1.0
    // Exercise every encoded Q5 value in every independent activation lane.
    for q in 0..32_u8 {
        for lane in 0..32 {
            let code = q & 15;
            block[2..6].copy_from_slice(&(if q >= 16 { 1u32 << lane } else { 0 }).to_le_bytes());
            block[6..].fill(0);
            block[6 + lane % 16] = code << (4 * (lane / 16));
            let mut x = [0.0; 32];
            x[lane] = 1.0;
            let mut y = [0.0];
            // SAFETY: ISA checked and inputs are exactly one valid 32-weight block.
            unsafe { candidate(&mut y, &block, &x) };
            assert_eq!(y[0], f32::from(q) - 16.0, "lane={lane} q={q}");
        }
    }
    for k in [32, 96, 896, 4864] {
        let n = 7;
        let (w, x) = make_data(n, k);
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        // SAFETY: ISA checked, lengths n*(k/32)*22, k, n; k divisible by 32.
        unsafe {
            matvec_gguf_q5_0_avx2_fma(&mut a, &w, &x, k);
            candidate(&mut b, &w, &x)
        };
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "k={k}"
        );
    }
}

#[test]
#[ignore = "serial release-only diagnostic; use centralized resource guard"]
fn s2_q5_shuffle_ab_micros() {
    assert!(!black_box(cfg!(debug_assertions)), "release build required");
    assert!(available(), "AVX2 and FMA required");
    for (n, k) in [(896, 896), (4864, 896), (896, 4864)] {
        let (w, x) = make_data(n, k);
        let mut outputs = [vec![0.0; n], vec![0.0; n]];
        for i in 0..13 {
            for j in 0..2 {
                let v = (i + j) % 2;
                let start = std::time::Instant::now();
                // SAFETY: checked AVX2+FMA and complete matrix/vector sizes.
                unsafe {
                    if v == 0 {
                        matvec_gguf_q5_0_avx2_fma(
                            black_box(&mut outputs[v]),
                            black_box(&w),
                            black_box(&x),
                            k,
                        );
                    } else {
                        candidate(black_box(&mut outputs[v]), black_box(&w), black_box(&x));
                    }
                }
                let ns = start.elapsed().as_nanos();
                black_box(&outputs[v]);
                if i >= 2 {
                    println!("S2_Q5_AB n={n} k={k} trial={} variant={v} ns={ns}", i - 2);
                }
            }
            assert!(
                outputs[0]
                    .iter()
                    .zip(&outputs[1])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
