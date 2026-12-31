//! Compressed multi-head latent attention with optional sparse indexing.
use super::{CpuGraph, Entry, Layer, Result, bad, dot, rms};
pub(super) struct Mla {
    pub rank: usize,
    pub value: usize,
    pub index_width: usize,
    pub index_heads: usize,
    pub top: usize,
    pub sigmoid: bool,
    pub normalize: bool,
    pub multiplier: f32,
    pub shared: usize,
}
fn rotate(v: &mut [f32], l: &Layer, pos: usize, neox: bool) {
    for j in 0..l.rot / 2 {
        let (a, b) = if neox {
            (j, j + l.rot / 2)
        } else {
            (2 * j, 2 * j + 1)
        };
        let (s, c) = (pos as f32 * l.base.powf(-2. * j as f32 / l.rot as f32)).sin_cos();
        (v[a], v[b]) = (v[a] * c - v[b] * s, v[a] * s + v[b] * c);
    }
}
impl Mla {
    // mirrors: src/models/deepseek2.cpp and src/models/deepseek32.cpp
    // mirrors: src/models/models.h aliases the Mistral 4 graph to DeepSeek 2.
    pub fn step(
        &self,
        g: &CpuGraph,
        l: &Layer,
        x: &[f32],
        cache: &[Entry],
        pos: usize,
        selected: &mut Vec<usize>,
    ) -> Result<(Vec<f32>, Entry)> {
        // mirrors: src/models/kimi-linear.cpp uses unrotated positional channels.
        let pos = if g.arch == crate::Arch::KIMI_LINEAR {
            0
        } else {
            pos
        };
        let p = &l.prefix;
        let proj = |key: &str, v: &[f32]| g.w.linear(&format!("{p}.{key}"), v, None);
        let qr = if g.w.has(&format!("{p}.attn_q_a.weight")) {
            g.norm(&format!("{p}.attn_q_a_norm"), proj("attn_q_a", x)?)?
        } else {
            vec![]
        };
        let q = if qr.is_empty() {
            proj("attn_q", x)?
        } else {
            proj("attn_q_b", &qr)?
        };
        let mut kv = proj("attn_kv_a_mqa", x)?;
        if kv.len().checked_sub(l.rot) != Some(self.rank) || q.len() != l.width * l.heads {
            return Err(bad("MLA projections"));
        }
        let mut pe = kv.split_off(self.rank);
        let mini = g.arch == crate::Arch::MINICPM3;
        rotate(&mut pe, l, pos, mini);
        let mut key = g.norm(&format!("{p}.attn_kv_a_norm"), kv)?;
        // mirrors: src/models/minicpm3.cpp. Expand the fused KV projection
        // before caching, with a shared positional key suffix on each head.
        // mirrors: src/models/plm.cpp uses adjacent pairs in the rotary suffix.
        if mini || g.arch == crate::Arch::PLM {
            let kv = proj("attn_kv_b", &key)?;
            let content = l.width - l.rot;
            let stride = content
                .checked_add(self.value)
                .ok_or_else(|| bad("KV width"))?;
            if stride.checked_mul(l.heads) != Some(kv.len()) {
                return Err(bad("KV projection"));
            }
            let mut entry = Entry {
                k: vec![],
                v: vec![],
            };
            for head in kv.chunks_exact(stride) {
                entry.k.extend_from_slice(&head[..content]);
                entry.k.extend_from_slice(&pe);
                entry.v.extend_from_slice(&head[content..]);
            }
            let mut out = vec![];
            for (h, query) in q.chunks_exact(l.width).enumerate() {
                let mut query = query.to_vec();
                rotate(&mut query[content..], l, pos, mini);
                let mut y = vec![0.; self.value];
                let mut peak = f32::NEG_INFINITY;
                let mut z = 0.;
                for row in cache.iter().chain(std::iter::once(&entry)) {
                    let score = dot(&query, &row.k[h * l.width..(h + 1) * l.width]) * g.scale;
                    let next = peak.max(score);
                    let old = (peak - next).exp();
                    let weight = (score - next).exp();
                    z = z * old + weight;
                    for (dst, v) in y
                        .iter_mut()
                        .zip(&row.v[h * self.value..(h + 1) * self.value])
                    {
                        *dst = *dst * old + weight * v;
                    }
                    peak = next;
                }
                out.extend(y.into_iter().map(|v| v / z));
            }
            return Ok((proj("attn_output", &out)?, entry));
        }
        key.extend(pe);
        let mut index = vec![];
        let mut scores = vec![];
        if self.top != 0 && l.full_indexer {
            let n = self.index_width;
            index = proj("indexer.attn_k", x)?;
            let mut iq = proj("indexer.attn_q_b", &qr)?;
            let weights = proj("indexer.proj", x)?;
            if n < l.rot
                || index.len() != n
                || n.checked_mul(self.index_heads) != Some(iq.len())
                || weights.len() != self.index_heads
            {
                return Err(bad("indexer"));
            }
            let mean = index.iter().sum::<f32>() / n as f32;
            for v in &mut index {
                *v -= mean
            }
            rms(
                &mut index,
                g.eps,
                g.w.expect(&format!("{p}.indexer.k_norm.weight"), &[n])?,
            );
            super::add(
                &mut index,
                g.w.expect(&format!("{p}.indexer.k_norm.bias"), &[n])?,
            )?;
            // mirrors: src/models/glm-dsa.cpp::get_rope_params_indexer
            let neox = g.arch != crate::Arch::GLM_DSA;
            rotate(&mut index, l, pos, neox);
            for h in iq.chunks_exact_mut(n) {
                rotate(h, l, pos, neox)
            }
            // A common orthogonal Hadamard transform preserves the F32 dot product.
            for k in cache.iter().map(|e| &e.v).chain(std::iter::once(&index)) {
                let score: f32 = iq
                    .chunks_exact(n)
                    .zip(&weights)
                    .map(|(h, w)| dot(h, k).max(0.) * w)
                    .sum();
                scores.push(score);
            }
        }
        let entry = Entry { k: key, v: index };
        // A shared indexer reuses positions, never the other layer's latent values.
        if l.full_indexer {
            selected.clear();
            selected.extend(0..=cache.len());
            if self.top > 0 && selected.len() > self.top {
                selected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                selected.truncate(self.top);
            }
        }
        let rows: Vec<_> = selected
            .iter()
            .map(|&i| if i == cache.len() { &entry } else { &cache[i] })
            .collect();
        let mut out = vec![];
        for (h, query) in q.chunks_exact(l.width).enumerate() {
            let (content, rope) = query.split_at(l.width - l.rot);
            let mut absorbed = g.w.linear(&format!("{p}.attn_k_b"), content, Some(h))?;
            if absorbed.len() != self.rank {
                return Err(bad("latent rank"));
            }
            let mut pe = rope.to_vec();
            rotate(&mut pe, l, pos, false);
            absorbed.extend(pe);
            let logits: Vec<_> = rows
                .iter()
                .map(|e| dot(&e.k, &absorbed) * g.scale)
                .collect();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut latent = vec![0.; self.rank];
            let mut sum = 0.;
            for (e, score) in rows.iter().zip(logits) {
                let weight = (score - max).exp();
                sum += weight;
                for (v, k) in latent.iter_mut().zip(&e.k) {
                    *v += weight * k
                }
            }
            for v in &mut latent {
                *v /= sum
            }
            let y = g.w.linear(&format!("{p}.attn_v_b"), &latent, Some(h))?;
            if y.len() != self.value {
                return Err(bad("MLA value width"));
            }
            out.extend(y)
        }
        // mirrors: src/models/bailingmoe3.cpp, sigmoid per head before projection
        if g.arch == crate::Arch::BAILINGMOE3 {
            let gate = proj("attn_gate", x)?;
            if gate.len() != l.heads {
                return Err(bad("MLA gate"));
            }
            for (head, z) in out.chunks_exact_mut(self.value).zip(gate) {
                for v in head {
                    *v /= 1. + (-z).exp();
                }
            }
        }
        Ok((proj("attn_output", &out)?, entry))
    }
}
