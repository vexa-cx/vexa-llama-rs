//! Scalar encoder searches for the IQ codebooks in ggml/src/ggml-quants.c.
use super::half;
use ggml::Type::{self, *};
use std::io::{Error, ErrorKind, Result};
use std::sync::OnceLock;

struct Grid {
    width: usize,
    bits: usize,
    shells: usize,
    points: Vec<[u8; 8]>,
    exact: Vec<Option<usize>>,
    neighbours: Vec<OnceLock<Vec<usize>>>,
}
// mirrors: ggml/src/ggml-quants.c::iq3xs_init_impl and iq2xs_init_impl
impl Grid {
    fn new(bytes: &[u8], bits: usize, shells: usize) -> Self {
        let width = if bits == 3 { 4 } else { 8 };
        let len = 1 << (bits * width);
        let mut exact = vec![None; len];
        let mut points = Vec::new();
        for (i, b) in bytes.chunks_exact(2).enumerate() {
            let id = u16::from_le_bytes([b[0], b[1]]) as usize;
            exact[id] = Some(i);
            points.push(std::array::from_fn(|j| {
                ((id >> (bits * j)) & ((1 << bits) - 1)) as u8
            }))
        }
        Self {
            width,
            bits,
            shells,
            points,
            exact,
            neighbours: (0..len).map(|_| OnceLock::new()).collect(),
        }
    }
    // Only build distance shells for patterns actually visited. Ties use grid index.
    fn candidates(&self, id: usize) -> &[usize] {
        self.neighbours[id].get_or_init(|| {
            let target: [i32; 8] =
                std::array::from_fn(|j| ((id >> (self.bits * j)) & ((1 << self.bits) - 1)) as i32);
            let mut distances = Vec::with_capacity(self.points.len());
            let mut shells = [i32::MAX; 3];
            for (i, p) in self.points.iter().enumerate() {
                let dist = (0..self.width)
                    .map(|j| (p[j] as i32 - target[j]).pow(2))
                    .sum::<i32>();
                if !shells.contains(&dist) && dist < shells[self.shells - 1] {
                    shells[self.shells - 1] = dist;
                    shells.sort_unstable()
                }
                distances.push((dist, i))
            }
            distances.retain(|p| p.0 <= shells[self.shells - 1]);
            distances.sort_unstable();
            distances.into_iter().map(|p| p.1).collect()
        })
    }
    // mirrors: ggml/src/ggml-quants.c::iq3_find_best_neighbour and iq2_find_best_neighbour
    fn choose(&self, x: &[f32], weights: &[f32], inv: f32, d: f32) -> (usize, bool) {
        let mut id = 0;
        let max = if self.bits == 3 { 7. } else { 2. };
        for (j, v) in x.iter().take(self.width).enumerate() {
            let l = (0.5 * (inv * v - 1.)).round_ties_even().clamp(0., max) as usize;
            id |= l << (j * self.bits)
        }
        if let Some(i) = self.exact[id] {
            return (i, true);
        }
        let mut best = f32::INFINITY;
        let mut index = 0;
        for &i in self.candidates(id) {
            let mut err = 0.;
            for j in 0..self.width {
                let diff = d * (2 * self.points[i][j] + 1) as f32 - x[j];
                err += weights[j] * diff * diff
            }
            if err < best {
                best = err;
                index = i
            }
        }
        (index, false)
    }
}
macro_rules! grid {
    ($name:literal,$bits:literal,$shells:literal) => {{
        static GRID: OnceLock<Grid> = OnceLock::new();
        GRID.get_or_init(|| {
            Grid::new(
                include_bytes!(concat!("grids/", $name, "-encode.bin")),
                $bits,
                $shells,
            )
        })
    }};
}
// mirrors: ggml/src/ggml-quants.c::make_qp_quants (nmax 4)
fn positive_scale(x: &[f32], w: &[f32], max: f32) -> f32 {
    let mut best = f32::INFINITY;
    let mut inv = 4. / max;
    for step in [0, -4, -3, -2, -1, 1, 2, 3, 4] {
        let id = (4. + 0.1 * step as f32) / max;
        let scale = 1. / id;
        let mut err = 0.;
        for (i, &v) in x.iter().enumerate() {
            let q = (id * v).round_ties_even().min(4.);
            let diff = v - scale * if step == 0 { q as i32 as u8 as f32 } else { q };
            err += w[i] * diff * diff
        }
        if err < best {
            best = err;
            inv = id
        }
    }
    let mut levels = [0.; 32];
    let (mut sx, mut ss) = (0., 0.);
    for (i, &v) in x.iter().enumerate() {
        let q = (inv * v).round_ties_even().min(4.);
        levels[i] = q as i32 as u8 as f32;
        sx += w[i] * v * q;
        ss += w[i] * q * q
    }
    for _ in 0..5 {
        let mut changed = false;
        for (i, &v) in x.iter().enumerate() {
            let l = levels[i];
            let mut a = sx - w[i] * v * l;
            let mut b = ss - w[i] * l * l;
            if a <= 0. || b <= 0. {
                continue;
            }
            let q = (v * b / a).round_ties_even().min(4.);
            if q == l {
                continue;
            }
            a += w[i] * v * q;
            b += w[i] * q * q;
            if a * a * ss > sx * sx * b {
                levels[i] = q as i32 as u8 as f32;
                sx = a;
                ss = b;
                changed = true
            }
        }
        if !changed {
            break;
        }
    }
    if ss > 0. { sx / ss } else { 0. }
}
#[derive(Clone, Copy, Default)]
struct Group {
    indices: [usize; 8],
    exact: [bool; 8],
    signs: [u8; 4],
    scale: f32,
}
fn fit(ty: Type, grid: &Grid, x: &[f32], w: &[f32]) -> Group {
    let mut g = Group::default();
    let parity = matches!(ty, IQ3_XXS | IQ2_XXS | IQ2_XS);
    let mut vals = [0.; 32];
    let mut sqrt = [0.; 32];
    for (j, chunk) in x.chunks_exact(8).enumerate() {
        let mut cost = f32::INFINITY;
        let mut least = 0;
        for (k, &v) in chunk.iter().enumerate() {
            let i = j * 8 + k;
            sqrt[i] = w[i].sqrt();
            vals[i] = v.abs();
            if v < 0. {
                g.signs[j] |= 1 << k
            }
            let c = w[i] * v * v;
            if c < cost {
                cost = c;
                least = k
            }
        }
        if parity {
            if g.signs[j].count_ones() % 2 != 0 {
                vals[j * 8 + least] *= -1.;
                g.signs[j] ^= 1 << least
            }
            g.signs[j] &= 127
        }
    }
    let vals = &vals[..x.len()];
    let mut max = vals.iter().copied().fold(0., f32::max);
    let eps = match ty {
        IQ3_XXS | IQ2_S => 1e-8,
        IQ3_S => 0.,
        _ => 1e-15,
    };
    if max == 0. || max < eps {
        return Group::default();
    }
    if ty == IQ2_XXS {
        max = 3. * positive_scale(vals, w, max);
        if max <= 0. {
            return Group::default();
        }
    }
    let count = x.len() / grid.width;
    let limit = if grid.bits == 3 { 15. } else { 5. };
    let delta = if grid.bits == 3 { 0.2 } else { 0.1 };
    let steps = match ty {
        IQ3_XXS => 15,
        IQ2_XXS => 6,
        _ => 9,
    };
    let sums = |indices: &[usize; 8]| {
        let (mut sx, mut ss) = (0., 0.);
        for (i, &v) in vals.iter().enumerate() {
            let q = (2 * grid.points[indices[i / grid.width]][i % grid.width] + 1) as f32;
            sx += w[i] * v * q;
            ss += w[i] * q * q
        }
        (sx, ss)
    };
    let mut best = 0.;
    for step in -steps..=steps {
        let inv = (limit + step as f32 * delta) / max;
        let mut trial = g;
        for j in 0..count {
            let off = j * grid.width;
            (trial.indices[j], trial.exact[j]) =
                grid.choose(&vals[off..], &sqrt[off..], inv, 1. / inv)
        }
        let (sx, ss) = sums(&trial.indices);
        if ss > 0. && sx * sx > best * ss {
            g = trial;
            g.scale = sx / ss;
            best = g.scale * sx
        }
    }
    if g.scale > 0. && (ty == IQ2_XXS || g.exact[..count].contains(&false)) {
        for j in 0..count {
            if g.exact[j] && !matches!(ty, IQ2_XXS | IQ3_S) {
                continue;
            }
            let off = j * grid.width;
            g.indices[j] = grid
                .choose(&vals[off..], &sqrt[off..], 1. / g.scale, g.scale)
                .0
        }
        let (sx, ss) = sums(&g.indices);
        if ss > 0. {
            g.scale = sx / ss
        }
    }
    if g.scale < 0. {
        g.scale = -g.scale;
        for s in &mut g.signs {
            *s ^= if parity { 127 } else { 255 }
        }
    }
    g
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_iq3_xxs_impl, quantize_row_iq3_s_impl,
// quantize_row_iq2_xxs_impl, quantize_row_iq2_xs_impl and quantize_row_iq2_s_impl.
/// Encode one IQ1, IQ2 or IQ3 block with optional nonnegative importance weights.
/// IQ1_S, IQ2_XXS and IQ2_XS default to uniform importance. Other formats default
/// to their unweighted reference search.
pub fn encode_iq(ty: Type, x: &[f32; 256], importance: Option<&[f32; 256]>) -> Result<Vec<u8>> {
    let (grid, width, factor) = match ty {
        IQ1_M | IQ1_S => (grid!("iq1", 2, 3), 16, 1.),
        IQ3_XXS => (grid!("iq3xxs", 3, 2), 32, 1.0125),
        IQ3_S => (grid!("iq3s", 3, 3), 32, 1.033),
        IQ2_XXS => (grid!("iq2xxs", 2, 2), 32, 1.),
        IQ2_XS => (grid!("iq2xs", 2, 2), 16, 1.),
        IQ2_S => (grid!("iq2s", 2, 1), 16, 0.9875),
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "expected IQ1, IQ2 or IQ3",
            ));
        }
    };
    if x.iter().any(|v| !v.is_finite())
        || importance.is_some_and(|a| a.iter().any(|v| !v.is_finite() || *v < 0.))
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "invalid IQ input or importance",
        ));
    }
    let uniform = matches!(ty, IQ2_XXS | IQ2_XS);
    let sigma = x.iter().map(|v| v * v).sum::<f32>() * if uniform { 1. } else { 2. } / 256.;
    let weights: [f32; 256] = std::array::from_fn(|i| {
        let sq = x[i] * x[i];
        match importance {
            Some(a) => a[i] * (sigma + sq).sqrt(),
            None if uniform || ty == IQ1_S => (sigma + sq).sqrt(),
            None if ty == IQ2_S => 0.25 * sigma + sq,
            None => sq,
        }
    });
    if matches!(ty, IQ1_S | IQ1_M) {
        return Ok(pack_ternary(grid, x, &weights, ty == IQ1_M));
    }
    let mut groups = [Group::default(); 16];
    let mut max = 0f32;
    for (j, src) in x.chunks_exact(width).enumerate() {
        groups[j] = fit(ty, grid, src, &weights[j * width..]);
        max = max.max(groups[j].scale)
    }
    let mut out = vec![0; ty.layout().1 as usize];
    if max == 0. {
        return Ok(out);
    }
    let d = max / 31.;
    out[..2].copy_from_slice(&half(d * factor).to_le_bytes());
    for (j, g) in groups.iter().take(256 / width).enumerate() {
        let sc = (0.5 * ((1. / d) * g.scale - 1.))
            .round_ties_even()
            .clamp(0., 15.) as u8;
        match ty {
            IQ2_XXS | IQ3_XXS => {
                let (lo, hi, count) = if ty == IQ2_XXS {
                    (2 + j * 8, 6 + j * 8, 4)
                } else {
                    (2 + j * 8, 66 + j * 4, 8)
                };
                for k in 0..count {
                    out[lo + k] = g.indices[k] as u8
                }
                let mut aux = (sc as u32) << 28;
                for k in 0..4 {
                    aux |= (g.signs[k] as u32) << (7 * k)
                }
                out[hi..hi + 4].copy_from_slice(&aux.to_le_bytes())
            }
            IQ2_XS => {
                for k in 0..2 {
                    let p = 2 + j * 4 + 2 * k;
                    let packed = g.indices[k] as u16 | ((g.signs[k] as u16) << 9);
                    out[p..p + 2].copy_from_slice(&packed.to_le_bytes())
                }
                out[66 + j / 2] |= sc << (4 * (j % 2))
            }
            IQ2_S => {
                for k in 0..2 {
                    let i = j * 2 + k;
                    out[2 + i] = g.indices[k] as u8;
                    out[34 + i] = g.signs[k];
                    out[66 + i / 4] |= ((g.indices[k] >> 8) as u8) << (2 * (i % 4))
                }
                out[74 + j / 2] |= sc << (4 * (j % 2))
            }
            _ => {
                for k in 0..8 {
                    out[2 + j * 8 + k] = g.indices[k] as u8;
                    out[66 + j] |= ((g.indices[k] >> 8) as u8) << k
                }
                out[74 + j * 4..78 + j * 4].copy_from_slice(&g.signs);
                out[106 + j / 2] |= sc << (4 * (j % 2))
            }
        }
    }
    Ok(out)
}

#[derive(Default, Clone, Copy)]
struct Ternary {
    scale: f32,
    shift: usize,
    indices: [usize; 4],
}
impl Ternary {
    fn delta(&self, k: usize, m: bool) -> f32 {
        let bit = if m { 2 >> k } else { 1 };
        if self.shift & bit == 0 { 0.125 } else { -0.125 }
    }
}
// mirrors: ggml/src/ggml-quants.c::quantize_row_iq1_s_impl and quantize_row_iq1_m_impl
fn ternary_group(grid: &Grid, x: &[f32], w: &[f32], m: bool) -> Ternary {
    let n = x.len();
    let mut result = Ternary::default();
    let max = x.iter().map(|v| v.abs()).fold(0., f32::max);
    if max < if m { 1e-7 } else { 1e-12 } {
        return result;
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut px = [[0.; 33]; 2];
    let mut pw = [[0.; 33]; 2];
    for (j, &i) in order.iter().enumerate() {
        let h = usize::from(m && i >= 8);
        px[h][j + 1] = px[h][j] + w[i] * x[i];
        pw[h][j + 1] = pw[h][j] + w[i];
        px[1 - h][j + 1] = px[1 - h][j];
        pw[1 - h][j + 1] = pw[1 - h][j]
    }
    let (mut best, mut cuts) = (-f32::MAX, None);
    for a in 0..=n {
        for b in a..=n {
            for shift in 0..if m { 4 } else { 2 } {
                let (sx, ss) = if m {
                    let half_sums = |h: usize, negative: bool| {
                        let q = if negative { 0.875 } else { 1.125 };
                        let sx = px[h][n] * q - (px[h][a] + px[h][b]);
                        let ss =
                            pw[h][n] * q * q + pw[h][a] * (3. - 2. * q) + pw[h][b] * (1. - 2. * q);
                        (sx, ss)
                    };
                    let (l, ll) = half_sums(0, shift & 2 != 0);
                    let (r, rr) = half_sums(1, shift & 1 != 0);
                    (l + r, ll + rr)
                } else {
                    let p = if shift == 0 { 0.125 } else { -0.125 };
                    let (u, v) = (p - 1., p + 1.);
                    let sx = px[0][a] * u + (px[0][b] - px[0][a]) * p + (px[0][n] - px[0][b]) * v;
                    let ss = pw[0][a] * u * u
                        + (pw[0][b] - pw[0][a]) * p * p
                        + (pw[0][n] - pw[0][b]) * v * v;
                    (sx, ss)
                };
                if ss > 0. && sx * sx > best * ss {
                    result.scale = sx / ss;
                    best = result.scale * sx;
                    result.shift = shift;
                    cuts = Some((a, b))
                }
            }
        }
    }
    let Some((a, b)) = cuts else { return result };
    let mut codes = [0usize; 32];
    for (j, &i) in order.iter().enumerate() {
        let q = usize::from(j >= a) + usize::from(j >= b);
        codes[i] = if result.scale < 0. { 2 - q } else { q }
    }
    if result.scale < 0. {
        result.scale = -result.scale;
        result.shift ^= if m { 3 } else { 1 }
    }
    let mut refit = false;
    for k in 0..n / 8 {
        let mut id = 0;
        for j in 0..8 {
            id |= codes[8 * k + j] << (2 * j)
        }
        if let Some(index) = grid.exact[id] {
            result.indices[k] = index;
            continue;
        }
        refit = true;
        // mirrors: ggml/src/ggml-quants.c::iq1_find_best_neighbour2
        let mut error = f32::MAX;
        for &index in grid.candidates(id) {
            let mut sum = 0.;
            for j in 0..8 {
                let q = grid.points[index][j] as f32 - 1. + result.delta(k, m);
                let diff = result.scale * q - x[8 * k + j];
                sum += w[8 * k + j] * diff * diff
            }
            if sum < error {
                error = sum;
                result.indices[k] = index
            }
        }
    }
    if refit {
        let (mut sx, mut ss) = (0., 0.);
        for i in 0..n {
            let q = grid.points[result.indices[i / 8]][i % 8] as f32 - 1. + result.delta(i / 8, m);
            sx += w[i] * q * x[i];
            ss += w[i] * q * q
        }
        if sx > 0. && ss > 0. {
            result.scale = sx / ss
        }
    }
    result
}
fn pack_ternary(grid: &Grid, x: &[f32; 256], w: &[f32; 256], m: bool) -> Vec<u8> {
    let width = if m { 16 } else { 32 };
    let mut groups = [Ternary::default(); 16];
    let mut max = 0f32;
    for (j, src) in x.chunks_exact(width).enumerate() {
        groups[j] = ternary_group(grid, src, &w[j * width..], m);
        max = max.max(groups[j].scale)
    }
    let mut out = vec![0; if m { 56 } else { 50 }];
    if max == 0. {
        return out;
    }
    let d = max / 15.;
    let mut scales = [0u16; 4];
    let (mut sx, mut ss) = (0., 0.);
    for (j, g) in groups.iter().take(256 / width).enumerate() {
        let l = (0.5 * ((1. / d) * g.scale - 1.))
            .round_ties_even()
            .clamp(0., 7.) as u16;
        if m {
            scales[j / 4] |= l << (3 * (j % 4));
            out[32 + j] = [0, 128, 8, 136][g.shift];
            for k in 0..2 {
                let index = g.indices[k];
                out[2 * j + k] = index as u8;
                out[32 + j] |= ((index >> 8) as u8) << (4 * k);
                for r in 0..8 {
                    let i = j * 16 + k * 8 + r;
                    let q =
                        (grid.points[index][r] as f32 - 1. + g.delta(k, true)) * (2 * l + 1) as f32;
                    sx += w[i] * q * x[i];
                    ss += w[i] * q * q
                }
            }
        } else {
            let mut high = (l << 12) | ((g.shift as u16) << 15);
            for k in 0..4 {
                out[2 + j * 4 + k] = g.indices[k] as u8;
                high |= ((g.indices[k] >> 8) as u16) << (3 * k)
            }
            out[34 + j * 2..36 + j * 2].copy_from_slice(&high.to_le_bytes())
        }
    }
    if m {
        let bits = half(if ss > 0. { sx / ss } else { d } * 1.1125);
        for (i, &s) in scales.iter().enumerate() {
            let packed = s | ((bits >> (4 * i)) << 12);
            out[48 + 2 * i..50 + 2 * i].copy_from_slice(&packed.to_le_bytes())
        }
    } else {
        out[..2].copy_from_slice(&half(d * 1.125).to_le_bytes())
    }
    out
}
