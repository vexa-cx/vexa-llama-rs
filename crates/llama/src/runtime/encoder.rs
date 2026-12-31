//! Bidirectional text encoders. Attention is evaluated per sequence.
use super::{CpuGraph, Layer, Result, add, bad, dot, rms};
use crate::{Arch::*, Input};
fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}
pub(super) fn gelu_erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let t = (1. + 0.3275911 * z.abs()).recip();
    let poly =
        (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t - 0.28449672) * t + 0.2548296) * t;
    0.5 * x * (1. + z.signum() * (1. - poly * (-z * z).exp()))
}
impl CpuGraph {
    pub(crate) fn is_encoder(&self) -> bool {
        crate::model::bert::supports(self.arch)
            || matches!(
                self.arch,
                GEMMA_EMBEDDING | LLAMA_EMBED | DREAM | LLADA | LLADA_MOE
            )
    }
    pub(crate) fn limit(&self) -> usize {
        self.context
    }
    fn enc_norm(&self, key: &str, mut x: Vec<f32>) -> Result<Vec<f32>> {
        if !matches!(
            self.arch,
            NEO_BERT | EUROBERT | GEMMA_EMBEDDING | LLAMA_EMBED | DREAM | LLADA | LLADA_MOE
        ) {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            for a in &mut x {
                *a -= mean
            }
        }
        let w = self.w.expect(&format!("{key}.weight"), &[x.len()])?;
        rms(&mut x, self.eps, w);
        if let Some(b) = self.w.optional(&format!("{key}.bias"), x.len())? {
            add(&mut x, b)?
        }
        Ok(x)
    }
    // mirrors: src/models/bert.cpp, modern-bert.cpp, neo-bert.cpp and eurobert.cpp
    pub(crate) fn encode(&self, rows: &[(usize, &Input)]) -> Result<Vec<Vec<f32>>> {
        if !self.is_encoder() || rows.is_empty() || rows.len() > self.context {
            return Err(bad("encoder batch"));
        }
        let d = self.w.get("token_embd.weight")?.dims[0];
        let pre = matches!(
            self.arch,
            MODERN_BERT
                | NEO_BERT
                | EUROBERT
                | GEMMA_EMBEDDING
                | LLAMA_EMBED
                | DREAM
                | LLADA
                | LLADA_MOE
        );
        let mut hidden = vec![];
        for &(pos, input) in rows {
            if pos >= self.context {
                return Err(bad("encoder position"));
            }
            let mut x = match input {
                Input::Token(id) => self.w.row("token_embd.weight", *id)?,
                Input::Embedding(v) if v.len() == d => v.clone(),
                _ => return Err(bad("embedding")),
            };
            if self.arch == GEMMA_EMBEDDING && matches!(input, Input::Token(_)) {
                for v in &mut x {
                    *v *= (d as f32).sqrt()
                }
            }
            if self.w.has("token_types.weight") {
                add(&mut x, &self.w.row("token_types.weight", 0)?)?
            }
            if self.arch == BERT {
                add(&mut x, &self.w.row("position_embd.weight", pos)?)?
            }
            if self.w.has("token_embd_norm.weight") {
                x = self.enc_norm("token_embd_norm", x)?
            }
            hidden.push(x)
        }
        for l in &self.layers {
            let p = &l.prefix;
            let mut bank = vec![];
            let nk = l.kv * l.width;
            for (input, (pos, _)) in hidden.iter().zip(rows) {
                let x = if pre && self.w.has(&format!("{p}.attn_norm.weight")) {
                    self.enc_norm(&format!("{p}.attn_norm"), input.clone())?
                } else {
                    input.clone()
                };
                let proj = |key: &str| self.w.linear(&format!("{p}.attn_{key}"), &x, None);
                let (mut q, mut k, v) = if self.w.has(&format!("{p}.attn_qkv.weight")) {
                    let mut q = proj("qkv")?;
                    if q.len().checked_sub(d).and_then(|v| v.checked_sub(nk)) != Some(nk) {
                        return Err(bad("encoder QKV"));
                    }
                    let v = q.split_off(d + nk);
                    let k = q.split_off(d);
                    (q, k, v)
                } else {
                    (proj("q")?, proj("k")?, proj("v")?)
                };
                if q.len() != l.heads * l.width || k.len() != nk || v.len() != nk {
                    return Err(bad("encoder widths"));
                }
                for (key, vec) in [("q", &mut q), ("k", &mut k)] {
                    let name = format!("{p}.attn_{key}_norm");
                    if !matches!(self.arch, GEMMA_EMBEDDING | LLADA_MOE)
                        && self.w.has(&format!("{name}.weight"))
                    {
                        *vec = self.enc_norm(&name, std::mem::take(vec))?
                    }
                    if !matches!(self.arch, BERT | JINA_BERT_V2) {
                        self.rotate(vec, &format!("{name}.weight"), *pos, l)?
                    }
                }
                bank.push((q, k, v))
            }
            for (i, x) in hidden.iter_mut().enumerate() {
                let mut out = vec![0.; d];
                for (h, (query, y)) in bank[i]
                    .0
                    .chunks_exact(l.width)
                    .zip(out.chunks_exact_mut(l.width))
                    .enumerate()
                {
                    let start = h / (l.heads / l.kv) * l.width;
                    let r = start..start + l.width;
                    let mut max = f32::NEG_INFINITY;
                    let mut sum = 0.;
                    for (j, (_, k, v)) in bank.iter().enumerate() {
                        if l.window > 0 && rows[i].0.abs_diff(rows[j].0) >= l.window {
                            continue;
                        }
                        let score = dot(query, &k[r.clone()]) * self.scale;
                        if score > max {
                            let scale = (max - score).exp();
                            for a in &mut *y {
                                *a *= scale
                            }
                            sum *= scale;
                            max = score
                        }
                        let w = (score - max).exp();
                        sum += w;
                        for (a, b) in y.iter_mut().zip(&v[r.clone()]) {
                            *a += w * b
                        }
                    }
                    for a in y {
                        *a /= sum
                    }
                }
                let mut att = self.w.linear(&format!("{p}.attn_output"), &out, None)?;
                if self.arch == GEMMA_EMBEDDING {
                    att = self.enc_norm(&format!("{p}.post_attention_norm"), att)?
                }
                add(&mut att, x)?;
                if !pre {
                    att = self.enc_norm(&format!("{p}.attn_output_norm"), att)?;
                    if self.w.has(&format!("{p}.attn_norm_2.weight")) {
                        add(&mut att, x)?;
                        att = self.enc_norm(&format!("{p}.attn_norm_2"), att)?
                    }
                }
                let b = if pre {
                    self.enc_norm(&format!("{p}.ffn_norm"), att.clone())?
                } else {
                    att.clone()
                };
                let mut ff = if matches!(self.arch, DREAM | LLADA | LLADA_MOE) {
                    self.ff(l, &b, &att, None)?
                } else {
                    self.encoder_ff(l, &b)?
                };
                if self.arch == GEMMA_EMBEDDING {
                    ff = self.enc_norm(&format!("{p}.post_ffw_norm"), ff)?
                }
                add(&mut att, &ff)?;
                *x = if pre {
                    att
                } else {
                    self.enc_norm(&format!("{p}.layer_output_norm"), att)?
                }
            }
        }
        for x in &mut hidden {
            if pre {
                *x = self.enc_norm(
                    if self.arch == NEO_BERT {
                        "enc.output_norm"
                    } else {
                        "output_norm"
                    },
                    std::mem::take(x),
                )?
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Err(bad("encoder output"));
            }
        }
        Ok(hidden)
    }
    fn encoder_ff(&self, l: &Layer, x: &[f32]) -> Result<Vec<f32>> {
        let p = &l.prefix;
        if l.routed {
            let logits = self.w.linear(&format!("{p}.ffn_gate_inp"), x, None)?;
            let mut ids: Vec<_> = (0..logits.len()).collect();
            ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let max = logits[ids[0]];
            let sum: f32 = logits.iter().map(|a| (a - max).exp()).sum();
            let mut out = vec![0.; x.len()];
            for &i in ids.iter().take(self.used) {
                let mut up = self.w.linear(&format!("{p}.ffn_up_exps"), x, Some(i))?;
                for a in &mut up {
                    *a = gelu(*a)
                }
                let mut y = self.w.linear(&format!("{p}.ffn_down_exps"), &up, Some(i))?;
                for a in &mut y {
                    *a *= (logits[i] - max).exp() / sum
                }
                add(&mut out, &y)?
            }
            return Ok(out);
        }
        let mut up = self.w.linear(&format!("{p}.ffn_up"), x, None)?;
        let n = self.w.get(&format!("{p}.ffn_down.weight"))?.dims[0];
        let activation = |v: f32| match self.arch {
            LLAMA_EMBED | NEO_BERT | EUROBERT | NOMIC_BERT => v / (1. + (-v).exp()),
            MODERN_BERT => gelu_erf(v),
            _ => gelu(v),
        };
        let gate = if self.w.has(&format!("{p}.ffn_gate.weight")) {
            self.w.linear(&format!("{p}.ffn_gate"), x, None)?
        } else if up.len().checked_sub(n) == Some(n) {
            let right = up.split_off(n);
            std::mem::replace(&mut up, right)
        } else {
            std::mem::replace(&mut up, vec![1.; n])
        };
        if up.len() != gate.len() {
            return Err(bad("encoder FFN"));
        }
        for (a, b) in up.iter_mut().zip(gate) {
            *a *= activation(b)
        }
        self.w.linear(&format!("{p}.ffn_down"), &up, None)
    }
    // mirrors: src/llama-graph.cpp::build_pooling
    pub(crate) fn rank(&self, mut x: Vec<f32>) -> Result<Vec<f32>> {
        let head = self.w.has("cls.weight");
        if head {
            x = self.w.linear("cls", &x, None)?;
            for a in &mut x {
                *a = if self.arch == MODERN_BERT {
                    gelu_erf(*a)
                } else {
                    a.tanh()
                }
            }
            if self.w.has("cls.norm.weight") {
                x = self.enc_norm("cls.norm", x)?
            }
        }
        if self.w.has("cls.output.weight") {
            self.w.linear("cls.output", &x, None)
        } else if head {
            Ok(x)
        } else {
            Err(bad("missing classifier"))
        }
    }
}

// mirrors: src/models/dream.cpp, llada.cpp and llada-moe.cpp
impl crate::Model {
    /// Evaluate one bidirectional denoising pass over all input positions.
    /// Each row contains raw vocabulary logits for the corresponding token.
    /// Callers choose which positions to mask or replace between passes.
    pub fn diffusion_logits(&self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        let g = self.graph.as_ref().ok_or_else(|| bad("missing graph"))?;
        if !matches!(g.arch, DREAM | LLADA | LLADA_MOE) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "expected a diffusion language model",
            ));
        }
        if ids.is_empty() || ids.len() > g.context {
            return Err(bad("diffusion sequence length"));
        }
        let tokens: Vec<_> = ids.iter().copied().map(Input::Token).collect();
        let rows: Vec<_> = tokens.iter().enumerate().collect();
        let output = if g.w.has("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        g.encode(&rows)?
            .into_iter()
            .map(|hidden| {
                let logits = g.w.product(output, &hidden, None)?;
                if logits.iter().any(|x| !x.is_finite()) {
                    return Err(bad("diffusion logits"));
                }
                Ok(logits)
            })
            .collect()
    }
}
