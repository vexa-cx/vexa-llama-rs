//! Text-only Qwen3.5 gated delta network. Each checkpoint stores the raw
//! convolution input and the recurrent matrix so prefix rollback is exact.
use super::{CpuGraph, Entry, Result, bad, dot, rms};
pub(super) struct Delta {
    pub size: usize,
    pub groups: usize,
    pub heads: usize,
    pub kernel: usize,
}
impl Delta {
    // mirrors: src/models/qwen35.cpp::build_layer_attn_linear
    pub fn step(
        &self,
        g: &CpuGraph,
        p: &str,
        x: &[f32],
        history: &[Entry],
    ) -> Result<(Vec<f32>, Entry)> {
        let Self {
            size: n,
            groups,
            heads,
            kernel,
        } = *self;
        if [n, groups, heads, kernel].contains(&0) || heads % groups != 0 {
            return Err(bad("SSM dimensions"));
        }
        let key = n.checked_mul(groups).ok_or_else(|| bad(p))?;
        let value = n.checked_mul(heads).ok_or_else(|| bad(p))?;
        let channels = key
            .checked_mul(2)
            .and_then(|v| v.checked_add(value))
            .ok_or_else(|| bad(p))?;
        let proj = |s: &str| g.w.linear(&format!("{p}.{s}"), x, None);
        let pair = |both: &str, a: &str, b: &str, an: usize, bn: usize| -> Result<_> {
            let (u, v) = if g.w.has(&format!("{p}.{both}.weight")) {
                let mut u = proj(both)?;
                if u.len().checked_sub(an) != Some(bn) {
                    return Err(bad(both));
                }
                let v = u.split_off(an);
                (u, v)
            } else {
                (proj(a)?, proj(b)?)
            };
            if u.len() != an || v.len() != bn {
                return Err(bad(both));
            }
            Ok((u, v))
        };
        let (raw, z) = pair("attn_qkv_gate", "attn_qkv", "attn_gate", channels, value)?;
        // mirrors: src/models/qwen3next.cpp::build_layer_attn_linear
        let next = g.arch == crate::Arch::QWEN3NEXT;
        let (beta, alpha) = if next {
            let combined = proj("ssm_ba")?;
            if heads.checked_mul(2) != Some(combined.len()) {
                return Err(bad("ssm_ba"));
            }
            let mut beta = vec![];
            let mut alpha = vec![];
            for block in combined.chunks_exact(combined.len() / groups) {
                let (b, a) = block.split_at(heads / groups);
                beta.extend_from_slice(b);
                alpha.extend_from_slice(a);
            }
            (beta, alpha)
        } else {
            pair("ssm_beta_alpha", "ssm_beta", "ssm_alpha", heads, heads)?
        };
        let get = |s: &str, dims: &[usize]| g.w.expect(&format!("{p}.{s}"), dims);
        let conv = get("ssm_conv1d.weight", &[kernel, channels])?;
        let dt = get("ssm_dt.bias", &[heads])?;
        let a = get("ssm_a", &[heads])?;
        let norm = get("ssm_norm.weight", &[n])?;
        let mut mix = vec![0.; channels];
        for (i, w) in conv.chunks_exact(kernel).enumerate() {
            let mut t = raw[i] * w[kernel - 1];
            for (entry, c) in history.iter().rev().zip(w[..kernel - 1].iter().rev()) {
                t += entry.k[i] * c
            }
            mix[i] = t / (1. + (-t).exp());
        }
        for h in mix[..2 * key].chunks_exact_mut(n) {
            let r = (dot(h, h)
                + if g.arch == crate::Arch::CLOVER_MOE {
                    1e-6
                } else {
                    g.eps
                })
            .sqrt()
            .recip();
            for b in h {
                *b *= r
            }
        }
        // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_gated_delta_net_one_chunk
        let len = value.checked_mul(n).ok_or_else(|| bad(p))?;
        let mut state = if let Some(prev) = history.last() {
            prev.v.clone()
        } else {
            let mut v = vec![];
            v.try_reserve_exact(len).map_err(|_| bad(p))?;
            v.resize(len, 0.);
            v
        };
        let mut output = vec![0.; value];
        for h in 0..heads {
            let offset = if next {
                h / (heads / groups) * n
            } else {
                h % groups * n
            };
            let q = &mix[offset..offset + n];
            let k = &mix[key + offset..key + offset + n];
            let t = alpha[h] + dt[h];
            let decay = (a[h] * (t.max(0.) + (-t.abs()).exp().ln_1p())).exp();
            let rate = 1. / (1. + (-beta[h]).exp());
            let y = &mut output[h * n..(h + 1) * n];
            for (j, b) in y.iter_mut().enumerate() {
                let i = h * n + j;
                let row = &mut state[i * n..(i + 1) * n];
                for v in &mut *row {
                    *v *= decay
                }
                let delta = (mix[2 * key + i] - dot(row, k)) * rate;
                for (v, w) in row.iter_mut().zip(k) {
                    *v += delta * w
                }
                *b = dot(row, q) / (n as f32).sqrt();
            }
            rms(y, g.eps, norm);
            for (v, b) in y.iter_mut().zip(&z[h * n..]) {
                *v *= b / (1. + (-b).exp())
            }
        }
        Ok((
            g.w.linear(&format!("{p}.ssm_out"), &output, None)?,
            Entry { k: raw, v: state },
        ))
    }
}
