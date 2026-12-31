// mirrors: ggml/src/ggml-impl.h::ggml_compute_fp32_to_fp16
/// Convert a float to ggml binary16 bits.
pub fn half(x: f32) -> u16 {
    let base = x.abs() * f32::from_bits(0x77800000) * f32::from_bits(0x08800000);
    let w = x.to_bits();
    let twice = w << 1;
    let bias = (twice & 0xff000000).max(0x71000000);
    let bits = (f32::from_bits((bias >> 1) + 0x07800000) + base).to_bits();
    let mag = if twice > 0xff000000 {
        0x7e00
    } else {
        ((bits >> 13) & 0x7c00) + (bits & 0xfff)
    };
    (((w >> 16) & 0x8000) | mag) as u16
}
// mirrors: ggml/src/ggml-impl.h::ggml_compute_fp16_to_fp32
/// Expand ggml binary16 bits.
pub fn float(h: u16) -> f32 {
    let w = u32::from(h) << 16;
    let t = w << 1;
    let v = if t < 1 << 27 {
        f32::from_bits((t >> 17) | (126 << 23)) - 0.5
    } else {
        f32::from_bits((t >> 4) + (0xe0 << 23)) * f32::from_bits(0x07800000)
    };
    f32::from_bits((w & 0x80000000) | v.to_bits())
}
fn scale(q: &[u8]) -> f32 {
    float(u16::from_le_bytes([q[0], q[1]]))
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_q4_0_ref
/// Pack 32 values into one little-endian block_q4_0.
pub fn q4_0(x: &[f32; 32]) -> [u8; 18] {
    let mut peak = 0f32;
    for &v in x {
        if v.abs() > peak.abs() {
            peak = v
        }
    }
    let d = peak / -8.;
    let inv = if d == 0. { 0. } else { 1. / d };
    let code = |i: usize| ((x[i] * inv + 8.5) as u8).min(15);
    let mut out = [0; 18];
    out[..2].copy_from_slice(&half(d).to_le_bytes());
    for j in 0..16 {
        out[2 + j] = code(j) | (code(j + 16) << 4)
    }
    out
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_q8_0_ref
/// Pack 32 values into one little-endian block_q8_0.
pub fn q8_0(x: &[f32; 32]) -> [u8; 34] {
    let d = x.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
    let inv = if d == 0. { 0. } else { 1. / d };
    let mut out = [0; 34];
    out[..2].copy_from_slice(&half(d).to_le_bytes());
    for j in 0..32 {
        out[2 + j] = (x[j] * inv).round() as i8 as u8
    }
    out
}
fn code(q: &[u8; 18], i: usize) -> i32 {
    i32::from((q[2 + i % 16] >> (4 * (i / 16))) & 15) - 8
}
/// Expand one block as in ggml-quants.c::dequantize_row_q4_0.
pub fn unpack_q4_0(q: &[u8; 18]) -> [f32; 32] {
    std::array::from_fn(|i| code(q, i) as f32 * scale(q))
}
/// Expand one block as in ggml-quants.c::dequantize_row_q8_0.
pub fn unpack_q8_0(q: &[u8; 34]) -> [f32; 32] {
    std::array::from_fn(|i| q[i + 2] as i8 as f32 * scale(q))
}
/// Single block of ggml-cpu/quants.c::ggml_vec_dot_q4_0_q8_0_generic.
pub fn dot(q: &[u8; 18], r: &[u8; 34]) -> f32 {
    let sum: i32 = (0..32)
        .map(|i| code(q, i) * i32::from(r[i + 2] as i8))
        .sum();
    sum as f32 * scale(q) * scale(r)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary16() {
        for h in 0..=u16::MAX {
            let v = float(h);
            if !v.is_nan() {
                assert_eq!(half(v), h)
            }
        }
        assert_eq!(float(1), 2f32.powi(-24));
        assert_eq!(half(1.), 0x3c00)
    }
    #[test]
    fn packed() {
        let x = std::array::from_fn(|i| (i % 16) as f32 - 8.);
        let a = q4_0(&x);
        assert_eq!(&a[..2], &[0, 60]);
        for i in 0..16 {
            assert_eq!(a[2 + i], i as u8 * 17)
        }
        assert_eq!(unpack_q4_0(&a), x);
        let y = std::array::from_fn(|i| 127. - i as f32 * 7.);
        let b = q8_0(&y);
        assert_eq!(unpack_q8_0(&b), y);
        assert_eq!(
            dot(&a, &b),
            x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>()
        );
    }
    #[test]
    fn fractional_dot() {
        let a = q4_0(&std::array::from_fn(|i| (i as f32).sin()));
        let b = q8_0(&std::array::from_fn(|i| (i as f32).cos()));
        let expected: f32 = unpack_q4_0(&a)
            .iter()
            .zip(unpack_q8_0(&b))
            .map(|(a, b)| a * b)
            .sum();
        assert!((dot(&a, &b) - expected).abs() < 1e-5)
    }
}
/// Additional block encoders, decoders and dot products.
mod blocks;
pub use blocks::*;
mod k;
pub use k::*;
mod iq;
pub use iq::*;
mod row;
pub use row::*;

// Compare unsigned binary32 magnitudes and retain the first sign on ties.
fn peak(x: &[f32]) -> f32 {
    let mut bits = 0u32;
    for &v in x {
        let next = v.to_bits();
        let mag = next & 0x7fff_ffff;
        if mag <= 0x7f80_0000 && mag > (bits & 0x7fff_ffff) {
            bits = next
        }
    }
    f32::from_bits(bits)
}
#[test]
fn signed_peak() {
    assert_eq!(peak(&[-5., 5., 4.]), -5.);
    assert_eq!(peak(&[5., -5., 4.]), 5.);
    for j in 0..16 {
        let row: [f32; 256] =
            std::array::from_fn(|i| (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.);
        for group in row.chunks_exact(16) {
            let max = group.iter().map(|x| x.abs()).fold(0., f32::max);
            assert_eq!(peak(group), *group.iter().find(|x| x.abs() == max).unwrap())
        }
    }
}
mod search;
pub use search::encode_iq;
