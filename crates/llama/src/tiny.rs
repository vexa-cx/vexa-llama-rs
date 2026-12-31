//! Single-layer Llama reference path for the 32-wide, 128-token fixture.
use ggml::{Graph, Op::*, Params, Tensor, Type};
use ggml_cpu::{Scheduler, quant::decode_row};
use gguf::Value;
use std::{
    io::{Error, ErrorKind, Result},
    path::Path,
};
fn bad() -> Error {
    Error::new(
        ErrorKind::InvalidData,
        "expected the one-layer tiny Llama layout",
    )
}
/// A one-head reference model for validating the CPU graph. No tokenizer or KV cache.
pub struct TinyModel {
    weights: Vec<Tensor>,
    scheduler: Scheduler,
}
impl TinyModel {
    /// Read the deterministic GGUF fixture with the given CPU thread count.
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        Self::parse(&std::fs::read(path)?, threads)
    }
    /// Validate tensor names and dimensions before expanding little-endian rows.
    pub fn parse(data: &[u8], threads: usize) -> Result<Self> {
        let m = gguf::Model::parse(data)?;
        let expected = [
            ("general.architecture", Value::Bytes(b"llama")),
            ("llama.block_count", Value::U32(1)),
            ("llama.embedding_length", Value::U32(32)),
            ("llama.feed_forward_length", Value::U32(64)),
            ("llama.attention.head_count", Value::U32(1)),
            ("llama.attention.head_count_kv", Value::U32(1)),
            ("llama.context_length", Value::U32(64)),
            ("llama.rope.dimension_count", Value::U32(32)),
            ("llama.rope.freq_base", Value::F32(10000.)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ];
        if m.big_endian || !expected.iter().all(|e| m.metadata.contains(e)) {
            return Err(bad());
        }
        let mut weights = Vec::new();
        for (name, width, rows) in [
            ("token_embd.weight", 32, 128),
            ("blk.0.attn_norm.weight", 32, 1),
            ("blk.0.attn_q.weight", 32, 32),
            ("blk.0.attn_k.weight", 32, 32),
            ("blk.0.attn_v.weight", 32, 32),
            ("blk.0.attn_output.weight", 32, 32),
            ("blk.0.ffn_norm.weight", 32, 1),
            ("blk.0.ffn_gate.weight", 32, 64),
            ("blk.0.ffn_up.weight", 32, 64),
            ("blk.0.ffn_down.weight", 64, 32),
            ("output_norm.weight", 32, 1),
            ("output.weight", 32, 128),
        ] {
            let t = m.tensors.iter().find(|t| t.name == name).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, format!("missing tensor {name}"))
            })?;
            if t.dims
                != if rows == 1 {
                    vec![width]
                } else {
                    vec![width, rows]
                }
            {
                return Err(bad());
            }
            weights.push(Tensor::new(
                name,
                [width as usize, rows as usize, 1, 1],
                decode_row(Type::try_from(t.dtype)?, t.data)?,
            )?)
        }
        if m.tensors.len() != weights.len() {
            return Err(bad());
        }
        Ok(Self {
            weights,
            scheduler: Scheduler::new(threads)?,
        })
    }
    // mirrors: src/models/llama.cpp::build_arch_graph (dense, single-head, no cache)
    /// Compute the last position's 128 logits. Set flash to stream causal attention.
    pub fn logits(&self, tokens: &[usize], flash: bool) -> Result<Vec<f32>> {
        let n = tokens.len();
        if !(1..=64).contains(&n) || tokens.iter().any(|&v| v >= 128) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid token or context length",
            ));
        }
        let mut g = Graph::default();
        for t in &self.weights {
            g.input(t.clone());
        }
        let mat = |g: &mut Graph, w, x| g.push(MUL_MAT, &[w, x], Params::None);
        let norm = |g: &mut Graph, w, x| {
            let r = g.push(RMS_NORM, &[x], Params::Scalar(1e-5))?;
            g.push(MUL, &[r, w], Params::None)
        };
        let x = g.push(GET_ROWS, &[0], Params::Rows(tokens.to_vec()))?;
        let h = norm(&mut g, 1, x)?;
        let rotate = |g: &mut Graph, w| {
            let p = mat(g, w, h)?;
            let shaped = g.push(RESHAPE, &[p], Params::Axes([32, 1, n, 1]))?;
            let z = g.push(
                ROPE,
                &[shaped],
                Params::Rope((0..n as i32).collect(), 10000., false),
            )?;
            g.push(RESHAPE, &[z], Params::Axes([32, n, 1, 1]))
        };
        let q = rotate(&mut g, 2)?;
        let k = rotate(&mut g, 3)?;
        let v = mat(&mut g, 4, h)?;
        let scale = 1. / 32f32.sqrt();
        let attention = if flash {
            g.push(FLASH_ATTN_EXT, &[q, k, v], Params::Scalar(scale))?
        } else {
            let scores = mat(&mut g, k, q)?;
            let scaled = g.push(SCALE, &[scores], Params::Scalar(scale))?;
            let mask = g.input(Tensor::new(
                "causal",
                [n, n, 1, 1],
                (0..n * n)
                    .map(|i| if i % n > i / n { f32::NEG_INFINITY } else { 0. })
                    .collect(),
            )?);
            let masked = g.push(ADD, &[scaled, mask], Params::None)?;
            let probs = g.push(SOFT_MAX, &[masked], Params::None)?;
            let vt = g.push(TRANSPOSE, &[v], Params::None)?;
            mat(&mut g, vt, probs)?
        };
        let projected = mat(&mut g, 5, attention)?;
        let residual = g.push(ADD, &[x, projected], Params::None)?;
        let last = g.push(GET_ROWS, &[residual], Params::Rows(vec![n - 1]))?;
        let f = norm(&mut g, 6, last)?;
        let gate = mat(&mut g, 7, f)?;
        let up = mat(&mut g, 8, f)?;
        let activated = g.push(GLU, &[gate, up], Params::None)?;
        let down = mat(&mut g, 9, activated)?;
        let hidden = g.push(ADD, &[last, down], Params::None)?;
        let final_state = norm(&mut g, 10, hidden)?;
        mat(&mut g, 11, final_state)?;
        self.scheduler.compute(&g)?;
        let logits = g.output()?.values();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        Ok(logits)
    }
    // mirrors: src/llama-sampler.cpp::llama_sampler_greedy_apply
    /// Return only the new token IDs, preferring the first maximum on ties.
    /// ```
    /// let model=vexa_llama_rs::TinyModel::load("../../tests/fixtures/tiny.gguf",1)?;
    /// assert_eq!(model.greedy(&[1],16,false)?.len(),16);
    /// # Ok::<(),std::io::Error>(())
    /// ```
    pub fn greedy(&self, prompt: &[usize], steps: usize, flash: bool) -> Result<Vec<usize>> {
        if prompt.is_empty()
            || prompt.len() > 64
            || steps > 65 - prompt.len()
            || prompt.iter().any(|&v| v >= 128)
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid generation length or token",
            ));
        }
        let mut ids = prompt.to_vec();
        for _ in 0..steps {
            let logits = self.logits(&ids, flash)?;
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i
                }
            }
            ids.push(best)
        }
        Ok(ids.split_off(prompt.len()))
    }
}
