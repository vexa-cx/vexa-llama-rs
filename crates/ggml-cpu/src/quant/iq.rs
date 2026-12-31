//! Nonlinear and lattice block formats from ggml/src/ggml-quants.c.
use super::{float, half, scale};
const VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
fn index(x: f32) -> u8 {
    VALUES
        .windows(2)
        .take_while(|p| x >= 0.5 * (p[0] as f32 + p[1] as f32))
        .count() as u8
}
use super::peak;
fn inverse(x: f32) -> f32 {
    if x == 0. { 0. } else { 1. / x }
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_iq4_nl_impl (unweighted)
fn fit(x: &[f32], xs: bool) -> (f32, f32) {
    let p = peak(x);
    if p.abs() < 1e-15 {
        return (0., 0.);
    }
    let initial = 1. / (if xs { -p } else { p } / -127.);
    let mut d = 0.;
    let mut best = 0.;
    for lane in 0..if xs { 16 } else { 1 } {
        let inv = if lane == 0 {
            initial
        } else {
            (lane - 135) as f32 / p
        };
        let (mut sx, mut ss) = (0., 0.);
        for &v in x {
            let q = VALUES[index(inv * v) as usize] as f32;
            let w = v * v;
            sx += w * q * v;
            ss += w * q * q;
        }
        if ss > 0. && (lane == 0 || sx * sx > best * ss) {
            d = sx / ss;
            best = d * sx
        }
    }
    (d, initial)
}
fn pack(out: &mut [u8], x: &[f32], inv: f32) {
    for j in 0..16 {
        out[j] = index(inv * x[j]) | (index(inv * x[j + 16]) << 4)
    }
}
/// quantize_row_iq4_nl_ref uses the initial codes and a fitted half scale.
pub fn iq4_nl(x: &[f32; 32]) -> [u8; 18] {
    let mut b = [0; 18];
    let (d, inv) = fit(x, false);
    b[..2].copy_from_slice(&half(d).to_le_bytes());
    if inv != 0. {
        pack(&mut b[2..], x, inv)
    }
    b
}
/// quantize_row_iq4_xs_ref fits eight groups sharing a half scale.
pub fn iq4_xs(x: &[f32; 256]) -> [u8; 136] {
    let mut b = [0; 136];
    let scales: [f32; 8] = std::array::from_fn(|j| fit(&x[j * 32..j * 32 + 32], true).0);
    let d = -peak(&scales) / 32.;
    b[..2].copy_from_slice(&half(d).to_le_bytes());
    for (j, s) in scales.into_iter().enumerate() {
        let l = (inverse(d) * s).round_ties_even().clamp(-32., 31.);
        let code = (l + 32.) as u8;
        b[2 + j / 4] |= (code >> 4) << (2 * (j % 4));
        b[4 + j / 2] |= (code & 15) << (4 * (j % 2));
        pack(&mut b[8 + j * 16..], &x[j * 32..], inverse(d * l))
    }
    b
}
fn value(data: &[u8], i: usize) -> f32 {
    VALUES[((data[i % 16] >> (4 * (i / 16))) & 15) as usize] as f32
}
/// dequantize_row_iq4_nl with the ggml-common.h codebook.
pub fn unpack_iq4_nl(b: &[u8; 18]) -> [f32; 32] {
    std::array::from_fn(|i| scale(b) * value(&b[2..], i))
}
fn nibble(x: u8, n: usize) -> u8 {
    (x >> (4 * (n % 2))) & 15
}
/// dequantize_row_iq4_xs with packed signed six-bit scales.
pub fn unpack_iq4_xs(b: &[u8; 136]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let j = i / 32;
        let s = nibble(b[4 + j / 2], j) | (((b[2 + j / 4] >> (2 * (j % 4))) & 3) << 4);
        scale(b) * (s as f32 - 32.) * value(&b[8 + j * 16..], i % 32)
    })
}
// Lookup tables from ggml/src/ggml-common.h in little-endian lane order.
const IQ2XXS: &[u8; 2048] = include_bytes!("grids/iq2xxs.bin");
const IQ2XS: &[u8; 4096] = include_bytes!("grids/iq2xs.bin");
const IQ2S: &[u8; 8192] = include_bytes!("grids/iq2s.bin");
const IQ3XXS: &[u8; 1024] = include_bytes!("grids/iq3xxs.bin");
const IQ3S: &[u8; 2048] = include_bytes!("grids/iq3s.bin");
const IQ1S: &[u8; 16384] = include_bytes!("grids/iq1s.bin");
fn short(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
// ksigns_iq2xs encodes even parity using the last sign bit.
fn signs(q: u8) -> u8 {
    q | (((q.count_ones() & 1) as u8) << 7)
}
fn signed(v: f32, s: u8, i: usize) -> f32 {
    if s & (1 << (i % 8)) == 0 { v } else { -v }
}
fn packed_signs(w: u32, i: usize) -> u8 {
    signs(((w >> (7 * (i / 8 % 4))) & 127) as u8)
}
/// ggml-quants.c::dequantize_row_iq2_xxs.
pub fn unpack_iq2_xxs(b: &[u8; 66]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let start = 2 + i / 32 * 8;
        let aux = word(&b[start + 4..]);
        let d = scale(b) * (0.5 + (aux >> 28) as f32) * 0.25;
        let idx = b[start + i / 8 % 4] as usize;
        signed(d * IQ2XXS[idx * 8 + i % 8] as f32, packed_signs(aux, i), i)
    })
}
/// ggml-quants.c::dequantize_row_iq2_xs.
pub fn unpack_iq2_xs(b: &[u8; 74]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let q = short(&b[2 + 2 * (i / 8)..]);
        let d = scale(b) * (0.5 + nibble(b[66 + i / 32], i / 16) as f32) * 0.25;
        signed(
            d * IQ2XS[(q as usize & 511) * 8 + i % 8] as f32,
            signs((q >> 9) as u8),
            i,
        )
    })
}
/// ggml-quants.c::dequantize_row_iq2_s.
pub fn unpack_iq2_s(b: &[u8; 82]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let g = i / 8;
        let idx = b[2 + g] as usize + 256 * ((b[66 + g / 4] >> (2 * (g % 4))) & 3) as usize;
        let d = scale(b) * (0.5 + nibble(b[74 + i / 32], i / 16) as f32) * 0.25;
        signed(d * IQ2S[idx * 8 + i % 8] as f32, b[34 + g], i)
    })
}
/// ggml-quants.c::dequantize_row_iq3_xxs.
pub fn unpack_iq3_xxs(b: &[u8; 98]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let aux = word(&b[66 + i / 32 * 4..]);
        let d = scale(b) * (0.5 + (aux >> 28) as f32) * 0.5;
        signed(
            d * IQ3XXS[b[2 + i / 4] as usize * 4 + i % 4] as f32,
            packed_signs(aux, i),
            i,
        )
    })
}
/// ggml-quants.c::dequantize_row_iq3_s.
pub fn unpack_iq3_s(b: &[u8; 110]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let g = i / 4;
        let idx = b[2 + g] as usize + 256 * ((b[66 + g / 8] >> (g % 8)) & 1) as usize;
        let d = scale(b) * (1 + 2 * nibble(b[106 + i / 64], i / 32)) as f32;
        signed(d * IQ3S[idx * 4 + i % 4] as f32, b[74 + i / 8], i)
    })
}
fn grid1(idx: usize, i: usize, negative: bool) -> f32 {
    IQ1S[idx * 8 + i % 8] as i8 as f32 + if negative { -0.125 } else { 0.125 }
}
/// ggml-quants.c::dequantize_row_iq1_s.
pub fn unpack_iq1_s(b: &[u8; 50]) -> [f32; 256] {
    std::array::from_fn(|i| {
        let g = i / 8;
        let h = short(&b[34 + g / 4 * 2..]);
        let idx = b[2 + g] as usize + 256 * ((h >> (3 * (g % 4))) & 7) as usize;
        scale(b) * (1 + 2 * ((h >> 12) & 7)) as f32 * grid1(idx, i, h & 0x8000 != 0)
    })
}
/// ggml-quants.c::dequantize_row_iq1_m, reconstructing the split binary16 scale.
pub fn unpack_iq1_m(b: &[u8; 56]) -> [f32; 256] {
    let sc: [u16; 4] = std::array::from_fn(|i| short(&b[48 + i * 2..]));
    let d = float(
        sc.iter()
            .enumerate()
            .fold(0, |bits, (j, s)| bits | ((s >> 12) << (4 * j))),
    );
    std::array::from_fn(|i| {
        let g = i / 8;
        let h = nibble(b[32 + g / 2], g);
        let idx = b[g] as usize + 256 * (h & 7) as usize;
        d * (1 + 2 * ((sc[i / 64] >> (3 * (i / 16 % 4))) & 7)) as f32 * grid1(idx, i, h & 8 != 0)
    })
}
