use super::peak;
use super::{half, scale};
fn reciprocal(x: f32) -> f32 {
    if x == 0. { 0. } else { 1. / x }
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_q4_1_ref, quantize_row_q5_0_ref, quantize_row_q5_1_ref
fn pack(x: &[f32; 32], out: &mut [u8], affine: bool, five: bool) {
    let levels = if five { 31 } else { 15 };
    let (d, m, bias) = if affine {
        let min = x.iter().copied().fold(f32::MAX, f32::min);
        let max = x.iter().copied().fold(f32::MIN, f32::max);
        out[2..4].copy_from_slice(&half(min).to_le_bytes());
        ((max - min) / levels as f32, min, 0.5)
    } else {
        (peak(x) / -16., 0., 16.5)
    };
    out[..2].copy_from_slice(&half(d).to_le_bytes());
    let inv = reciprocal(d);
    let start = out.len() - 16;
    for (i, &v) in x.iter().enumerate() {
        let q = (((v - m) * inv + bias) as u8).min(levels);
        out[start + i % 16] |= (q & 15) << (4 * (i / 16));
        if five {
            out[start - 4 + i / 8] |= (q >> 4) << (i % 8)
        }
    }
}
fn code(b: &[u8], i: usize) -> i32 {
    let start = b.len() - 16;
    let lo = (b[start + i % 16] >> (4 * (i / 16))) & 15;
    let hi = if start > 4 {
        ((b[start - 4 + i / 8] >> (i % 8)) & 1) << 4
    } else {
        0
    };
    i32::from(lo | hi) - if b.len() == 22 { 16 } else { 0 }
}
macro_rules! codec{
($name:ident,$decode:ident,$len:literal,$affine:literal,$five:literal)=>{
#[doc=concat!("Encode a little-endian block_",stringify!($name)," using ggml-quants.c reference rounding.")]
pub fn $name(x:&[f32;32])->[u8;$len]{let mut b=[0;$len];pack(x,&mut b,$affine,$five);b}
#[doc=concat!("Expand a block as in ggml-quants.c::dequantize_row_",stringify!($name),".")]
pub fn $decode(b:&[u8;$len])->[f32;32]{
let m=if $affine{scale(&b[2..])}else{0.};
std::array::from_fn(|i|if $affine {scale(b)*code(b,i) as f32+m} else {scale(b)*code(b,i) as f32})
}
}}
codec!(q4_1, unpack_q4_1, 20, true, false);
codec!(q5_0, unpack_q5_0, 22, false, true);
codec!(q5_1, unpack_q5_1, 24, true, true);
// mirrors: ggml/src/ggml-quants.c::quantize_row_q8_1_ref
/// Encode block_q8_1 with the scaled integer sum in its second half field.
pub fn q8_1(x: &[f32; 32]) -> [u8; 36] {
    let mut b = [0; 36];
    let d = peak(x).abs() / 127.;
    let inv = reciprocal(d);
    let mut sum = 0i32;
    for (i, v) in x.iter().enumerate() {
        let q = (v * inv).round() as i8;
        sum += i32::from(q);
        b[4 + i] = q as u8
    }
    b[..2].copy_from_slice(&half(d).to_le_bytes());
    b[2..4].copy_from_slice(&half(d * sum as f32).to_le_bytes());
    b
}
/// Expand block_q8_1 values without applying the auxiliary sum.
pub fn unpack_q8_1(b: &[u8; 36]) -> [f32; 32] {
    std::array::from_fn(|i| scale(b) * b[4 + i] as i8 as f32)
}
// mirrors: ggml/src/ggml-cpu/quants.c::ggml_vec_dot_q4_1_q8_1_generic
fn product(a: &[u8], b: &[u8]) -> f32 {
    let y = &b[b.len() - 32..];
    let sum: i32 = (0..32).map(|i| code(a, i) * i32::from(y[i] as i8)).sum();
    let dot = scale(a) * scale(b) * sum as f32;
    if b.len() == 36 {
        dot + scale(&a[2..]) * scale(&b[2..])
    } else {
        dot
    }
}
/// ggml_vec_dot_q4_1_q8_1_generic for one pair.
pub fn dot_q4_1(a: &[u8; 20], b: &[u8; 36]) -> f32 {
    product(a, b)
}
/// ggml_vec_dot_q5_0_q8_0_generic for one pair.
pub fn dot_q5_0(a: &[u8; 22], b: &[u8; 34]) -> f32 {
    product(a, b)
}
/// ggml_vec_dot_q5_1_q8_1_generic for one pair.
pub fn dot_q5_1(a: &[u8; 24], b: &[u8; 36]) -> f32 {
    product(a, b)
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_q1_0_ref
/// Store mean absolute magnitude and 128 signs in block_q1_0.
pub fn q1_0(x: &[f32; 128]) -> [u8; 18] {
    let mut b = [0; 18];
    let d = x.iter().map(|v| v.abs()).sum::<f32>() / 128.;
    b[..2].copy_from_slice(&half(d).to_le_bytes());
    for (i, &v) in x.iter().enumerate() {
        b[2 + i / 8] |= u8::from(v >= 0.) << (i % 8)
    }
    b
}
/// ggml-quants.c::dequantize_row_q1_0.
pub fn unpack_q1_0(b: &[u8; 18]) -> [f32; 128] {
    std::array::from_fn(|i| {
        if b[2 + i / 8] & (1 << (i % 8)) == 0 {
            -scale(b)
        } else {
            scale(b)
        }
    })
}
/// ggml-quants.c::quantize_row_q2_0_ref with four codes per byte.
pub fn q2_0(x: &[f32; 64]) -> [u8; 18] {
    let d = peak(x).abs();
    let mut b = [0; 18];
    let inv = reciprocal(d);
    b[..2].copy_from_slice(&half(d).to_le_bytes());
    for (i, v) in x.iter().enumerate() {
        b[2 + i / 4] |= (((v * inv).round() + 1.).clamp(0., 3.) as u8) << (2 * (i % 4))
    }
    b
}
/// ggml-quants.c::dequantize_row_q2_0 including code 3 for twice the scale.
pub fn unpack_q2_0(b: &[u8; 18]) -> [f32; 64] {
    std::array::from_fn(|i| scale(b) * (((b[2 + i / 4] >> (2 * (i % 4))) & 3) as f32 - 1.))
}
/// ggml-quants.c::quantize_row_q8_K_ref with sixteen signed group sums.
pub fn q8_k(x: &[f32; 256]) -> [u8; 292] {
    let mut b = [0; 292];
    let p = peak(x);
    if p == 0. {
        return b;
    }
    let inv = -127. / p;
    b[..4].copy_from_slice(&(1. / inv).to_le_bytes());
    for (i, group) in x.chunks_exact(16).enumerate() {
        let mut sum = 0i16;
        for (j, v) in group.iter().enumerate() {
            let q = (inv * v).round_ties_even() as i8;
            b[4 + 16 * i + j] = q as u8;
            sum += i16::from(q)
        }
        b[260 + i * 2..262 + i * 2].copy_from_slice(&sum.to_le_bytes())
    }
    b
}
/// ggml-quants.c::dequantize_row_q8_K.
pub fn unpack_q8_k(b: &[u8; 292]) -> [f32; 256] {
    let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    std::array::from_fn(|i| d * b[4 + i] as i8 as f32)
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_tq1_0_ref and quantize_row_ptq1_0_ref
fn ternary(x: &[f32], b: &mut [u8], widths: [usize; 3]) {
    let d = peak(x).abs();
    let inv = reciprocal(d);
    let (mut src, mut dst) = (0, 0);
    for (stage, width) in widths.into_iter().enumerate() {
        let digits = if stage == 2 { 4 } else { 5 };
        for lane in 0..width {
            let mut q = 0u16;
            for k in 0..digits {
                q = q * 3 + ((x[src + lane + k * width] * inv).round() + 1.) as u16
            }
            if digits == 4 {
                q *= 3
            }
            b[dst + lane] = (q * 256).div_ceil(243) as u8
        }
        src += digits * width;
        dst += width;
    }
    b[dst..].copy_from_slice(&half(d).to_le_bytes())
}
fn trits<const N: usize>(b: &[u8], widths: [usize; 3]) -> [f32; N] {
    let d = scale(&b[b.len() - 2..]);
    let mut y = [0.; N];
    let mut src = 0;
    let mut dst = 0;
    for (stage, width) in widths.into_iter().enumerate() {
        let digits = if stage == 2 { 4 } else { 5 };
        for p in [1, 3, 9, 27, 81].into_iter().take(digits) {
            for &v in &b[src..src + width] {
                let digit = (u16::from(v.wrapping_mul(p)) * 3) >> 8;
                y[dst] = (digit as f32 - 1.) * d;
                dst += 1;
            }
        }
        src += width
    }
    y
}
/// Encode block_tq1_0 with 32, 16 and 4 lanes.
pub fn tq1_0(x: &[f32; 256]) -> [u8; 54] {
    let mut b = [0; 54];
    ternary(x, &mut b, [32, 16, 4]);
    b
}
/// ggml-quants.c::dequantize_row_tq1_0.
pub fn unpack_tq1_0(b: &[u8; 54]) -> [f32; 256] {
    trits(b, [32, 16, 4])
}
/// Encode block_ptq1_0 with 16, 8 and 2 lanes.
pub fn ptq1_0(x: &[f32; 128]) -> [u8; 28] {
    let mut b = [0; 28];
    ternary(x, &mut b, [16, 8, 2]);
    b
}
/// ggml-quants.c::dequantize_row_ptq1_0.
pub fn unpack_ptq1_0(b: &[u8; 28]) -> [f32; 128] {
    trits(b, [16, 8, 2])
}
/// ggml-quants.c::quantize_row_tq2_0_ref.
pub fn tq2_0(x: &[f32; 256]) -> [u8; 66] {
    let d = peak(x).abs();
    let inv = reciprocal(d);
    let mut b = [0; 66];
    for (i, v) in x.iter().enumerate() {
        b[i / 128 * 32 + i % 32] |= (((v * inv).round() + 1.) as u8) << (2 * (i / 32 % 4))
    }
    b[64..].copy_from_slice(&half(d).to_le_bytes());
    b
}
/// ggml-quants.c::dequantize_row_tq2_0.
pub fn unpack_tq2_0(b: &[u8; 66]) -> [f32; 256] {
    std::array::from_fn(|i| {
        scale(&b[64..]) * (((b[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3) as f32 - 1.)
    })
}
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
// mirrors: ggml/src/ggml-quants.c::best_index_mxfp4
fn fp4(x: &[f32], d: f32, b: &mut [u8]) {
    for (i, &v) in x.iter().enumerate() {
        let mut best = f32::INFINITY;
        let mut code = 0;
        for (j, &k) in FP4.iter().enumerate() {
            let err = (k as f32 * d - v).abs();
            if err < best {
                best = err;
                code = j as u8
            }
        }
        b[i % b.len()] |= code << (4 * (i / b.len()))
    }
}
fn read4(b: &[u8], i: usize) -> f32 {
    FP4[((b[i % b.len()] >> (4 * (i / b.len()))) & 15) as usize] as f32
}
fn e8(e: u8) -> f32 {
    f32::from_bits(if e < 2 {
        0x00200000 << e
    } else {
        u32::from(e - 1) << 23
    })
}
/// ggml-quants.c::quantize_row_mxfp4_ref.
pub fn mxfp4(x: &[f32; 32]) -> [u8; 17] {
    let a = peak(x).abs();
    let mut b = [0; 17];
    if a > 0. {
        b[0] = (a.log2().floor() as i32 + 125) as u8
    }
    fp4(x, e8(b[0]), &mut b[1..]);
    b
}
/// ggml-quants.c::dequantize_row_mxfp4.
pub fn unpack_mxfp4(b: &[u8; 17]) -> [f32; 32] {
    std::array::from_fn(|i| read4(&b[1..], i) * e8(b[0]))
}
// mirrors: ggml/src/ggml-impl.h::ggml_fp32_to_ue4m3
fn ue(x: f32) -> u8 {
    let bits = x.to_bits();
    let exp = (bits >> 23) as i32 - 120;
    if exp <= 0 {
        return ((x * 512. + 0.5) as u8).min(7);
    }
    if exp >= 15 {
        return 126;
    }
    let code = (exp as u8) * 8 + ((bits >> 20) & 7) as u8 + ((bits >> 19) & 1) as u8;
    if code >= 120 { 126 } else { code }
}
fn ue_scale(e: u8) -> f32 {
    let exp = (e >> 3) & 15;
    let m = (e & 7) as f32;
    if e == 127 {
        0.
    } else if exp == 0 {
        m / 1024.
    } else {
        (1. + m / 8.) * 2f32.powi(exp as i32 - 8)
    }
}
/// ggml-quants.c::quantize_row_nvfp4_ref.
pub fn nvfp4(x: &[f32; 64]) -> [u8; 36] {
    let mut b = [0; 36];
    for (i, group) in x.chunks_exact(16).enumerate() {
        b[i] = ue(peak(group).abs() / 6.);
        fp4(group, ue_scale(b[i]), &mut b[4 + i * 8..12 + i * 8])
    }
    b
}
/// ggml-quants.c::dequantize_row_nvfp4.
pub fn unpack_nvfp4(b: &[u8; 36]) -> [f32; 64] {
    std::array::from_fn(|i| {
        let s = i / 16;
        read4(&b[4 + s * 8..12 + s * 8], i % 16) * ue_scale(b[s])
    })
}
/// ggml-impl.h::ggml_compute_fp32_to_bf16, round to nearest even.
pub fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        (bits >> 16) as u16 | 64
    } else {
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
}
/// ggml-impl.h::ggml_compute_bf16_to_fp32.
pub fn unpack_bf16(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
/// ggml-impl.h::ggml_fp32_to_f8_e4m3 with saturation and canonical NaN.
pub fn f8_e4m3(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 24) & 128) as u8;
    let x = x.abs();
    if x.is_nan() {
        return 127;
    }
    if x >= 448. {
        return sign | 126;
    }
    if x < 0.015625 {
        return sign | (x * 512.).round_ties_even() as u8;
    }
    let exp = ((x.to_bits() >> 23) - 120) as u8;
    let frac = ((x.to_bits() & 0x7fffff) as f32 / 1048576.).round_ties_even() as u8;
    sign | (exp * 8 + frac).min(126)
}
/// ggml-impl.h::ggml_f8_e4m3_to_fp32, preserving negative zero.
pub fn unpack_f8_e4m3(b: u8) -> f32 {
    let mag = b & 127;
    if mag == 127 {
        return f32::NAN;
    }
    let exp = u32::from(mag >> 3);
    let m = u32::from(mag & 7);
    let v = if exp == 0 {
        (m as f32 / 512.).to_bits()
    } else {
        ((exp + 120) << 23) | (m << 20)
    };
    f32::from_bits(v | (u32::from(b & 128) << 24))
}
