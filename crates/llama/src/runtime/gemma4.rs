//! Per-layer inputs and residual projections.
use super::{CpuGraph, Result, add, bad, rms};
impl CpuGraph {
    // mirrors: src/models/gemma4.cpp::project_per_layer_inputs
    pub(super) fn per_layer(&self, id: usize, x: &[f32]) -> Result<Vec<f32>> {
        if self.per == 0 {
            return Ok(vec![]);
        }
        let mut y = self.w.linear("per_layer_model_proj", x, None)?;
        let tokens = self.w.row("per_layer_token_embd.weight", id)?;
        if self.per.checked_mul(self.layers.len()) != Some(y.len()) || tokens.len() != y.len() {
            return Err(bad("per-layer inputs"));
        }
        let norm = self.w.expect("per_layer_proj_norm.weight", &[self.per])?;
        for head in y.chunks_exact_mut(self.per) {
            rms(head, self.eps * x.len() as f32, norm)
        }
        for (v, t) in y.iter_mut().zip(tokens) {
            *v = (*v + t * (self.per as f32).sqrt()) * std::f32::consts::FRAC_1_SQRT_2
        }
        Ok(y)
    }
    // mirrors: src/models/gemma4.cpp::graph
    pub(super) fn finish_layer(&self, p: &str, x: &mut [f32], input: &[f32]) -> Result<()> {
        if !input.is_empty() {
            let mut gate = self.w.linear(&format!("{p}.inp_gate"), x, None)?;
            if gate.len() != input.len() {
                return Err(bad("input gate"));
            }
            for (b, t) in gate.iter_mut().zip(input) {
                *b *= 0.5 * (1. + (0.7978846 * *b * (1. + 0.044715 * *b * *b)).tanh()) * t
            }
            let y = self.w.linear(&format!("{p}.proj"), &gate, None)?;
            add(x, &self.norm(&format!("{p}.post_norm"), y)?)?;
        }
        if let Some(scale) = self
            .w
            .optional(&format!("{p}.layer_output_scale.weight"), 1)?
        {
            for a in x {
                *a *= scale[0]
            }
        }
        Ok(())
    }
}
