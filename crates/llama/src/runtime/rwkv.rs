//! Recurrent time-mix and channel-mix blocks.
use super::{CpuGraph, Entry, Result, add, bad, dot};
use crate::Arch;
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn blend(x: &[f32], prev: &[f32], f: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(prev)
        .zip(f)
        .map(|((&a, &b), &t)| a + (b - a) * t)
        .collect()
}
impl CpuGraph {
    // mirrors: src/models/rwkv6-base.cpp and src/models/rwkv7-base.cpp
    pub(super) fn rwkv_block(
        &self,
        layer: &super::Layer,
        residual: &mut [f32],
        prev: Option<&Entry>,
        first: &mut Vec<f32>,
    ) -> Result<Entry> {
        let p = &layer.prefix;
        let hybrid = matches!(self.arch, Arch::ARWKV7 | Arch::RWKV6QWEN2);
        let n = residual.len();
        let h = self.wkv;
        let seven = matches!(self.arch, Arch::RWKV7 | Arch::ARWKV7);
        let x = self.norm(&format!("{p}.attn_norm"), residual.to_vec())?;
        let zero = vec![0.; n * 2];
        let old = prev.map_or(zero.as_slice(), |v| &v.k);
        let weight =
            |name: &str, dims: &[usize]| self.w.expect(&format!("{p}.{name}.weight"), dims);
        let t = |key: &str| weight(&format!("time_mix_{key}"), &[n]);
        let mat = |name: &str, v: &[f32]| self.w.linear(&format!("{p}.{name}"), v, None);
        let project = |name: &str, v: &[f32]| -> Result<Vec<f32>> {
            let y = mat(&format!("time_mix_{name}"), v)?;
            if y.len() != n {
                return Err(bad(name));
            }
            Ok(y)
        };
        let pair = |base: &str, v: &[f32], f: fn(f32) -> f32| -> Result<Vec<f32>> {
            let mut u = mat(&format!("time_mix_{base}1"), v)?;
            for a in &mut u {
                *a = f(*a)
            }
            project(&format!("{base}2"), &u)
        };
        let mut state = if let Some(e) = prev {
            e.v.clone()
        } else {
            vec![0.; n.checked_mul(h).ok_or_else(|| bad(p))?]
        };
        let mut y = vec![0.; n];
        let mut extra = vec![0.; n];
        let gate = if seven {
            // mirrors: src/models/arwkv7.cpp
            let gated = self.w.has(&format!("{p}.time_mix_g1.weight"));
            if gated != self.w.has(&format!("{p}.time_mix_g2.weight")) || !gated && !hybrid {
                return Err(bad("RWKV7 gate pair"));
            }
            let lerp = weight("time_mix_lerp_fused", &[n, 1, 1, if gated { 6 } else { 5 }])?;
            let input = |i: usize| blend(&x, old, &lerp[i * n..(i + 1) * n]);
            let r = project("receptance", &input(0))?;
            let mut w = pair("w", &input(1), f32::tanh)?;
            add(&mut w, t("w0")?)?;
            let mut k = project("key", &input(2))?;
            let xv = input(3);
            let mut v = project("value", &xv)?;
            if first.is_empty() {
                first.clone_from(&v)
            } else {
                let mut f = pair("v", &xv, |x| x)?;
                add(&mut f, t("v0")?)?;
                for i in 0..n {
                    v[i] += (first[i] - v[i]) * sigmoid(f[i])
                }
            }
            let mut a = pair("a", &input(4), |x| x)?;
            add(&mut a, t("a0")?)?;
            let kk = t("k_k")?;
            let ka = t("k_a")?;
            let rk = t("r_k")?;
            for base in (0..n).step_by(h) {
                let mut unit: Vec<_> = (base..base + h).map(|i| k[i] * kk[i]).collect();
                let norm = dot(&unit, &unit).sqrt().max(1e-12);
                let mut bonus = 0.;
                for (j, u) in unit.iter_mut().enumerate() {
                    let i = base + j;
                    *u /= norm;
                    a[i] = sigmoid(a[i]);
                    k[i] *= 1. + (a[i] - 1.) * ka[i];
                    w[i] = (-0.606531 * sigmoid(w[i])).exp();
                    bonus += k[i] * r[i] * rk[i];
                }
                // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_rwkv_wkv7_f32
                for i in base..base + h {
                    let row = &mut state[i * h..(i + 1) * h];
                    let sa = -dot(row, &unit);
                    for (j, s) in row.iter_mut().enumerate() {
                        let ix = base + j;
                        *s = *s * w[ix] + v[i] * k[ix] + sa * unit[j] * a[ix];
                        y[i] += *s * r[ix]
                    }
                    extra[i] = v[i] * bonus;
                }
            }
            if gated {
                pair("g", &input(5), sigmoid)?
            } else {
                vec![1.; n]
            }
        } else {
            let seed = blend(&x, old, weight("time_mix_lerp_x", &[n, 1, 1])?);
            let mut low = mat("time_mix_w1", &seed)?;
            if low.len() % 5 != 0 {
                return Err(bad("time_mix_w1"));
            }
            for a in &mut low {
                *a = a.tanh()
            }
            let fused = if self.w.has(&format!("{p}.time_mix_lerp_fused.weight")) {
                Some(weight("time_mix_lerp_fused", &[n, 1, 1, 5])?)
            } else {
                None
            };
            let mut mixed = vec![];
            for (i, (key, block)) in ["w", "k", "v", "r", "g"]
                .iter()
                .zip(low.chunks_exact(low.len() / 5))
                .enumerate()
            {
                let mut f = self.w.linear(&format!("{p}.time_mix_w2"), block, Some(i))?;
                let base = if let Some(full) = fused {
                    &full[i * n..(i + 1) * n]
                } else {
                    weight(&format!("time_mix_lerp_{key}"), &[n, 1, 1])?
                };
                add(&mut f, base)?;
                mixed.push(blend(&x, old, &f));
            }
            let mut w = pair("decay_w", &mixed[0], f32::tanh)?;
            add(&mut w, t("decay")?)?;
            // mirrors: src/models/rwkv6qwen2.cpp and rwkv6-base.cpp
            let kv = |key: &str, v: &[f32]| -> Result<Vec<f32>> {
                if !hybrid {
                    return project(key, v);
                }
                let values = mat(&format!("time_mix_{key}"), v)?;
                if values.len() != layer.kv * h {
                    return Err(bad(key));
                }
                let repeats = n / values.len();
                let mut expanded = Vec::with_capacity(n);
                for head in values.chunks_exact(h) {
                    for _ in 0..repeats {
                        expanded.extend_from_slice(head);
                    }
                }
                Ok(expanded)
            };
            let k = kv("key", &mixed[1])?;
            let v = kv("value", &mixed[2])?;
            let r = project("receptance", &mixed[3])?;
            let u = if hybrid {
                None
            } else {
                Some(weight("time_mix_first", &[h, n / h])?)
            };
            // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_rwkv_wkv6_f32
            for i in 0..n {
                let decay = (-w[i].exp()).exp();
                for j in 0..h {
                    let ix = i / h * h + j;
                    let kv = k[i] * v[ix];
                    let s = &mut state[i * h + j];
                    if let Some(first) = u {
                        y[ix] += (*s + kv * first[i]) * r[i];
                        *s = *s * decay + kv;
                    } else {
                        // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_gla_f32
                        *s = *s * decay + (k[i] - k[i] * decay) * v[ix];
                        y[ix] += *s * (r[i] / (h as f32).sqrt());
                    }
                }
            }
            let mut gate = project("gate", &mixed[4])?;
            for a in &mut gate {
                *a = if hybrid {
                    sigmoid(*a)
                } else {
                    *a * sigmoid(*a)
                }
            }
            gate
        };
        let ln = self.w.has(&format!("{p}.time_mix_ln.weight"));
        if ln != self.w.has(&format!("{p}.time_mix_ln.bias")) {
            return Err(bad("RWKV normalization pair"));
        }
        if !hybrid || seven && ln {
            for row in y.chunks_exact_mut(h) {
                let mean = row.iter().sum::<f32>() / h as f32;
                for v in &mut *row {
                    *v -= mean
                }
                let inv = (dot(row, row) / h as f32 + 64e-5).sqrt().recip();
                for v in row {
                    *v *= inv
                }
            }
            let ln = t("ln")?;
            let bias = self.w.expect(&format!("{p}.time_mix_ln.bias"), &[n])?;
            for i in 0..n {
                y[i] = y[i] * ln[i] + bias[i];
            }
        }
        for i in 0..n {
            y[i] = (y[i] + extra[i]) * gate[i];
        }
        add(residual, &project("output", &y)?)?;
        if hybrid {
            let channel = self.norm(&format!("{p}.ffn_norm"), residual.to_vec())?;
            add(residual, &self.ff(layer, &channel, residual, None)?)?;
            return Ok(Entry { k: x, v: state });
        }
        let channel = self.norm(&format!("{p}.attn_norm_2"), residual.to_vec())?;
        let shifted =
            |name: &str| -> Result<_> { Ok(blend(&channel, &old[n..], weight(name, &[n, 1, 1])?)) };
        let mut key = mat("channel_mix_key", &shifted("channel_mix_lerp_k")?)?;
        for a in &mut key {
            *a = a.max(0.).powi(2)
        }
        let mut value = mat("channel_mix_value", &key)?;
        if !seven {
            let r = mat("channel_mix_receptance", &shifted("channel_mix_lerp_r")?)?;
            if r.len() != n {
                return Err(bad(p));
            }
            for (v, b) in value.iter_mut().zip(r) {
                *v *= sigmoid(b)
            }
        }
        add(residual, &value)?;
        Ok(Entry {
            k: [x, channel].concat(),
            v: state,
        })
    }
}
