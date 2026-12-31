//! Per-channel Kimi delta attention. The checkpoint stores raw convolution
//! inputs in k and the updated value-by-key matrix in v.
// mirrors: src/models/kimi-linear.cpp and src/models/bailingmoe3.cpp
use super::{CpuGraph, Entry, Layer, Result, bad, dot, rms};

pub(super) struct Kda {
    pub width: usize,
    pub taps: usize,
    pub lower: Option<f32>,
}
impl Kda {
    pub fn step(
        &self,
        g: &CpuGraph,
        l: &Layer,
        x: &[f32],
        cache: &[Entry],
    ) -> Result<(Vec<f32>, Entry)> {
        let p = &l.prefix;
        let n = self.width;
        let m = n.checked_mul(l.heads).ok_or_else(|| bad(p))?;
        let size = m.checked_mul(n).ok_or_else(|| bad(p))?;
        let linear = |name: &str, input: &[f32]| g.w.linear(&format!("{p}.{name}"), input, None);
        let raw = if g.w.has(&format!("{p}.attn_qkv.weight")) {
            linear("attn_qkv", x)?
        } else {
            let mut raw = vec![];
            for key in ["attn_q", "attn_k", "attn_v"] {
                let v = linear(key, x)?;
                if v.len() != m {
                    return Err(bad(key));
                }
                raw.extend(v)
            }
            raw
        };
        if m.checked_mul(3) != Some(raw.len()) {
            return Err(bad("KDA QKV"));
        }
        let mut mixed = vec![0.; raw.len()];
        for (part, name) in ["q", "k", "v"].iter().enumerate() {
            let w = g.w.get(&format!("{p}.ssm_conv1d_{name}.weight"))?;
            let t = self.taps;
            if w.dims != [t, 1, m] && w.dims != [t, 1, m, 1] {
                return Err(bad("KDA convolution"));
            }
            for (j, coeff) in w.data.chunks_exact(t).enumerate() {
                let i = part * m + j;
                let mut v = raw[i] * coeff[t - 1];
                for (past, c) in cache.iter().rev().zip(coeff[..t - 1].iter().rev()) {
                    v += past.k[i] * c;
                }
                mixed[i] = v / (1. + (-v).exp());
            }
        }
        let (qk, v) = mixed.split_at_mut(2 * m);
        for h in qk.chunks_exact_mut(n) {
            let scale = (dot(h, h) + g.eps).sqrt().recip();
            for a in h {
                *a *= scale;
            }
        }
        let (q, k) = qk.split_at(m);
        let project = |key: &str| -> Result<Vec<f32>> {
            let a = linear(&format!("ssm_{key}_a"), x)?;
            let y = if self.lower.is_some() {
                a
            } else {
                if a.len() != n {
                    return Err(bad("KDA projection rank"));
                }
                linear(&format!("ssm_{key}_b"), &a)?
            };
            if y.len() != m {
                return Err(bad("KDA gate width"));
            }
            Ok(y)
        };
        let mut decay = project("f")?;
        let gate = project("g")?;
        let beta = linear("ssm_beta", x)?;
        let dt = g.w.expect(&format!("{p}.ssm_dt.bias"), &[m])?;
        let a = g.w.get(&format!("{p}.ssm_a"))?;
        if beta.len() != l.heads || (a.dims != [1, l.heads] && a.dims != [1, l.heads, 1, 1]) {
            return Err(bad("KDA heads"));
        }
        let norm = g.w.expect(&format!("{p}.ssm_norm.weight"), &[n])?;
        let mut state = if let Some(prev) = cache.last() {
            prev.v.clone()
        } else {
            let mut data = Vec::new();
            data.try_reserve_exact(size).map_err(|_| bad(p))?;
            data.resize(size, 0.);
            data
        };
        let mut out = vec![0.; m];
        for (h, y) in out.chunks_exact_mut(n).enumerate() {
            let range = h * n..(h + 1) * n;
            let factors = &mut decay[range.clone()];
            for (f, b) in factors.iter_mut().zip(&dt[range.clone()]) {
                let z = *f + b;
                let a = a.data[h];
                *f = match self.lower {
                    Some(bound) => bound / (1. + (-a * z).exp()),
                    None => a * (z.max(0.) + (-z.abs()).exp().ln_1p()),
                }
                .exp();
            }
            let rate = 1. / (1. + (-beta[h]).exp());
            let key = &k[range.clone()];
            for (j, b) in y.iter_mut().enumerate() {
                let i = h * n + j;
                let row = &mut state[i * n..(i + 1) * n];
                for (s, f) in row.iter_mut().zip(factors.iter()) {
                    *s *= f;
                }
                let delta = (v[i] - dot(row, key)) * rate;
                for (s, d) in row.iter_mut().zip(key) {
                    *s += d * delta;
                }
                *b = dot(row, &q[range.clone()]) / (n as f32).sqrt();
            }
            rms(y, g.eps, norm);
            for (b, z) in y.iter_mut().zip(&gate[range]) {
                *b /= 1. + (-z).exp();
            }
        }
        Ok((linear("attn_output", &out)?, Entry { k: raw, v: state }))
    }
}
