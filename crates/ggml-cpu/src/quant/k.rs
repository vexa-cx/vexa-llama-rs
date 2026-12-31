//! Scalar codecs for 256-element superblocks in ggml/src/ggml-quants.c.
use super::scale;
fn low2(q: &[u8], i: usize) -> u8 {
    (q[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3
}
/// dequantize_row_q2_K with four-bit group scales and minima.
pub fn unpack_q2_k(b: &[u8; 84]) -> [f32; 256] {
    let d = scale(&b[80..]);
    let min = scale(&b[82..]);
    std::array::from_fn(|i| {
        let s = b[i / 16];
        d * (s & 15) as f32 * low2(&b[16..], i) as f32 - min * (s >> 4) as f32
    })
}
/// dequantize_row_q3_K with packed six-bit scales and a separate high mask.
pub fn unpack_q3_k(b: &[u8; 110]) -> [f32; 256] {
    let d = scale(&b[108..]);
    let s = &b[96..108];
    std::array::from_fn(|i| {
        let g = i / 16;
        let lo = (s[g % 8] >> (4 * (g / 8))) & 15;
        let hi = (s[8 + g % 4] >> (2 * (g / 4))) & 3;
        let sc = (lo | (hi << 4)) as f32 - 32.;
        let q = low2(&b[32..], i) as f32
            - if b[i % 32] & (1 << (i / 32)) == 0 {
                4.
            } else {
                0.
            };
        d * sc * q
    })
}
// mirrors: ggml/src/ggml-quants.c::get_scale_min_k4
fn scale_min(s: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (s[g] & 63, s[g + 4] & 63)
    } else {
        (
            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
        )
    }
}
fn unpack(b: &[u8], five: bool) -> [f32; 256] {
    let d = scale(b);
    let min = scale(&b[2..]);
    let data = &b[b.len() - 128..];
    std::array::from_fn(|i| {
        let g = i / 32;
        let (sc, m) = scale_min(&b[4..16], g);
        let lo = (data[i / 64 * 32 + i % 32] >> (4 * (g % 2))) & 15;
        let hi = if five {
            ((b[16 + i % 32] >> g) & 1) << 4
        } else {
            0
        };
        d * sc as f32 * (lo | hi) as f32 - min * m as f32
    })
}
/// dequantize_row_q4_K with 32 values per scale.
pub fn unpack_q4_k(b: &[u8; 144]) -> [f32; 256] {
    unpack(b, false)
}
/// dequantize_row_q5_K with an additional high-bit plane.
pub fn unpack_q5_k(b: &[u8; 176]) -> [f32; 256] {
    unpack(b, true)
}
/// dequantize_row_q6_K with signed byte scales.
pub fn unpack_q6_k(b: &[u8; 210]) -> [f32; 256] {
    let d = scale(&b[208..]);
    std::array::from_fn(|i| {
        let lo = (b[i / 128 * 64 + i % 64] >> (4 * (i / 64 % 2))) & 15;
        let hi = low2(&b[128..], i);
        d * b[192 + i / 16] as i8 as f32 * ((lo | (hi << 4)) as f32 - 32.)
    })
}
use super::{float, half};
fn store(dst: &mut [u8], v: f32) -> f32 {
    let bits = half(v);
    dst[..2].copy_from_slice(&bits.to_le_bytes());
    float(bits)
}
fn level(x: f32, max: f32) -> u8 {
    x.round_ties_even().clamp(0., max) as u8
}
// mirrors: ggml/src/ggml-quants.c::make_qkx2_quants
fn fit(x: &[f32], levels: &mut [u8], limit: f32) -> (f32, f32) {
    let mad = limit == 3.;
    let rms = if mad {
        0.
    } else {
        (x.iter().map(|v| v * v).sum::<f32>() / 32.).sqrt()
    };
    let mut weights = [0.; 32];
    let (mut sw, mut sx) = (0., 0.);
    let (mut min, mut max) = (0f32, x[0]);
    for (i, &v) in x.iter().enumerate() {
        min = min.min(v);
        max = max.max(v);
        weights[i] = rms + v.abs();
        sw += weights[i];
        sx += weights[i] * v;
    }
    if min == max {
        return (0., -min);
    }
    let inv = limit / (max - min);
    let mut d = 1. / inv;
    for (q, v) in levels.iter_mut().zip(x) {
        *q = level(inv * (v - min), limit)
    }
    let error = |qs: &[u8], d: f32, m: f32| {
        let mut sum = 0.;
        for (i, &v) in x.iter().enumerate() {
            let diff = d * qs[i] as f32 + m - v;
            sum += weights[i] * if mad { diff.abs() } else { diff * diff }
        }
        sum
    };
    let mut best = error(levels, d, min);
    let (start, steps) = if limit == 15. { (-1., 20) } else { (-0.5, 15) };
    let mut candidate = [0; 32];
    for step in 0..=steps {
        let inv = (start + 0.1 * step as f32 + limit) / (max - min);
        let (mut sl, mut sl2, mut sxl) = (0., 0., 0.);
        for (i, &v) in x.iter().enumerate() {
            candidate[i] = level(inv * (v - min), limit);
            let l = candidate[i] as f32;
            let wl = weights[i] * l;
            sl += wl;
            sl2 += wl * l;
            sxl += wl * v;
        }
        let det = sw * sl2 - sl * sl;
        if det <= 0. {
            continue;
        }
        let mut scale = (sw * sxl - sx * sl) / det;
        let mut offset = (sl2 * sx - sl * sxl) / det;
        if offset > 0. {
            offset = 0.;
            scale = sxl / sl2
        }
        let err = error(&candidate, scale, offset);
        if err < best {
            best = err;
            d = scale;
            min = offset;
            levels.copy_from_slice(&candidate[..x.len()])
        }
    }
    (d, -min)
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_q2_K_ref, quantize_row_q4_K_ref, quantize_row_q5_K_ref
fn affine(x: &[f32; 256], b: &mut [u8], bits: u32) {
    let width = if bits == 2 { 16 } else { 32 };
    let limit = ((1 << bits) - 1) as f32;
    let mut levels = [0; 256];
    let mut groups = [(0., 0.); 16];
    let (mut ds, mut dm) = (0f32, 0f32);
    for (j, (src, dst)) in x
        .chunks_exact(width)
        .zip(levels.chunks_exact_mut(width))
        .enumerate()
    {
        let (s, m) = fit(src, dst, limit);
        groups[j] = (s, m);
        ds = ds.max(s);
        dm = dm.max(m)
    }
    let (off, cap) = if bits == 2 { (80, 15.) } else { (0, 63.) };
    let inverse = |v: f32| if v > 0. { cap / v } else { 0. };
    let d = store(&mut b[off..], ds / cap);
    let min = store(&mut b[off + 2..], dm / cap);
    for (j, chunk) in levels.chunks_exact_mut(width).enumerate() {
        let (s, m) = groups[j];
        let sc = level(inverse(ds) * s, cap);
        let mc = level(inverse(dm) * m, cap);
        if bits == 2 {
            b[j] = sc | (mc << 4)
        } else if j < 4 {
            b[4 + j] = sc;
            b[8 + j] = mc
        } else {
            b[8 + j] = (sc & 15) | (mc << 4);
            b[j] |= (sc >> 4) << 6;
            b[j + 4] |= (mc >> 4) << 6
        }
        let step = d * sc as f32;
        if step != 0. {
            for (i, q) in chunk.iter_mut().enumerate() {
                *q = level((x[j * width + i] + min * mc as f32) / step, limit)
            }
        }
    }
    for (i, q) in levels.into_iter().enumerate() {
        if bits == 2 {
            b[16 + i / 128 * 32 + i % 32] |= q << (2 * (i / 32 % 4))
        } else {
            if bits == 5 {
                b[16 + i % 32] |= (q >> 4) << (i / 32)
            }
            let idx = b.len() - 128 + i / 64 * 32 + i % 32;
            b[idx] |= (q & 15) << (4 * (i / 32 % 2))
        }
    }
}
/// Pack one block_q2_K using the reference weighted absolute error search.
pub fn q2_k(x: &[f32; 256]) -> [u8; 84] {
    let mut b = [0; 84];
    affine(x, &mut b, 2);
    b
}
/// Pack one block_q4_K with six-bit scales and minima.
pub fn q4_k(x: &[f32; 256]) -> [u8; 144] {
    let mut b = [0; 144];
    affine(x, &mut b, 4);
    b
}
/// Pack one block_q5_K including the high-bit plane.
pub fn q5_k(x: &[f32; 256]) -> [u8; 176] {
    let mut b = [0; 176];
    affine(x, &mut b, 5);
    b
}
use super::peak;
fn signed(v: f32, n: f32) -> f32 {
    v.round_ties_even().clamp(-n, n - 1.)
}
// mirrors: ggml/src/ggml-quants.c::make_q3_quants and make_qx_quants (rmse_type 1)
fn fit_signed(x: &[f32], dst: &mut [u8], n: f32) -> f32 {
    let p = peak(x);
    if p.abs() < 1e-15 {
        return 0.;
    }
    let evaluate = |inv: f32| {
        let mut codes = [0.; 16];
        let (mut sx, mut ss) = (0., 0.);
        for (i, &v) in x.iter().enumerate() {
            let q = signed(v * inv, n);
            codes[i] = q;
            let w = v * v;
            sx += w * v * q;
            ss += w * q * q;
        }
        (codes, sx, ss)
    };
    let (mut codes, mut sx, mut ss) = evaluate(-n / p);
    if n == 4. {
        for _ in 0..5 {
            let mut changed = false;
            for (q, &v) in codes.iter_mut().zip(x) {
                let w = v * v;
                let mut a = sx - w * v * *q;
                if a <= 0. {
                    continue;
                }
                let mut b = ss - w * *q * *q;
                let next = signed(v * b / a, n);
                if next == *q {
                    continue;
                }
                a += w * v * next;
                b += w * next * next;
                if b > 0. && a * a * ss > sx * sx * b {
                    *q = next;
                    sx = a;
                    ss = b;
                    changed = true
                }
            }
            if !changed {
                break;
            }
        }
    } else {
        let mut best = if ss > 0. { sx / ss * sx } else { 0. };
        for step in -9..=9 {
            if step == 0 {
                continue;
            }
            let (trial, a, b) = evaluate(-(n + 0.1 * step as f32) / p);
            if b > 0. && a * a > best * b {
                codes = trial;
                sx = a;
                ss = b;
                best = a / b * a
            }
        }
    }
    for (out, q) in dst.iter_mut().zip(codes) {
        *out = (q + n) as u8
    }
    if ss > 0. { sx / ss } else { 0. }
}
fn symmetric(x: &[f32; 256], b: &mut [u8], three: bool) {
    let (n, cap) = if three { (4., 32.) } else { (32., 128.) };
    let mut qs = [0; 256];
    let mut scales = [0.; 16];
    for (j, (src, dst)) in x.chunks_exact(16).zip(qs.chunks_exact_mut(16)).enumerate() {
        scales[j] = fit_signed(src, dst, n)
    }
    let p = peak(&scales);
    if p == 0. || (!three && p.abs() < 1e-15) {
        return;
    }
    let inv = -cap / p;
    let off = b.len() - 2;
    let d = store(&mut b[off..], 1. / inv);
    for (j, s) in scales.into_iter().enumerate() {
        let sc = signed(s * inv, cap);
        if three {
            let l = (sc + 32.) as u8;
            b[96 + j % 8] |= (l & 15) << (4 * (j / 8));
            b[104 + j % 4] |= (l >> 4) << (2 * (j / 4))
        } else {
            b[192 + j] = sc as i8 as u8
        }
        let step = d * sc;
        if step != 0. {
            for i in j * 16..j * 16 + 16 {
                qs[i] = (signed(x[i] / step, n) + n) as u8
            }
        }
    }
    for (i, q) in qs.into_iter().enumerate() {
        let col = i / 128 * 32 + i % 32;
        let shift = 2 * (i / 32 % 4);
        if three {
            b[i % 32] |= (q >> 2) << (i / 32);
            b[32 + col] |= (q & 3) << shift
        } else {
            b[i / 128 * 64 + i % 64] |= (q & 15) << (4 * (i / 64 % 2));
            b[128 + col] |= (q >> 4) << shift
        }
    }
}
/// ggml-quants.c::quantize_row_q3_K_ref with six-bit signed group scales.
pub fn q3_k(x: &[f32; 256]) -> [u8; 110] {
    let mut b = [0; 110];
    symmetric(x, &mut b, true);
    b
}
/// ggml-quants.c::quantize_row_q6_K_ref with eight-bit signed group scales.
pub fn q6_k(x: &[f32; 256]) -> [u8; 210] {
    let mut b = [0; 210];
    symmetric(x, &mut b, false);
    b
}
