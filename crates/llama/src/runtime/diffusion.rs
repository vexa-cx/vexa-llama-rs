// mirrors: examples/diffusion/diffusion.cpp and diffusion-cli.cpp
use super::{CpuGraph, bad};
use crate::{Arch, Input, Model};
use std::io::{Error, ErrorKind, Result};

/// How to distribute greedy denoising over a fixed-length continuation.
#[derive(Clone, Copy, Debug)]
pub enum DiffusionSchedule {
    /// Resolve equal-sized blocks from left to right, splitting steps evenly.
    Blocks(usize),
    /// Resolve the entire suffix together with a final time in [0, 1).
    Timesteps(f32),
}

impl DiffusionSchedule {
    fn plan(self, count: usize, steps: usize) -> Result<(usize, usize)> {
        if count == 0 || steps == 0 || steps > count {
            return Err(bad("diffusion steps"));
        }
        match self {
            Self::Blocks(size) if size > 0 && count % size == 0 && steps % (count / size) == 0 => {
                Ok((size, steps / (count / size)))
            }
            Self::Timesteps(eps) if (0.0..1.0).contains(&eps) => Ok((count, steps)),
            _ => Err(bad("diffusion schedule")),
        }
    }

    fn transfer(self, i: usize, steps: usize, remaining: usize) -> usize {
        if i + 1 == steps {
            return remaining;
        }
        match self {
            Self::Blocks(size) => size / steps + usize::from(i < size % steps),
            Self::Timesteps(eps) => {
                let time = |n: usize| 1. - n as f32 / steps as f32 * (1. - eps);
                (remaining as f32 * (1. - time(i + 1) / time(i))) as usize
            }
        }
    }
}

// The mask is reserved for unresolved positions. Equal logits favor the lower ID.
fn candidate(logits: &[f32], mask: usize) -> Result<(usize, f32)> {
    let mut best = None;
    for (id, &x) in logits.iter().enumerate() {
        if !x.is_finite() {
            return Err(bad("diffusion score"));
        }
        if id != mask && best.is_none_or(|(_, peak)| x > peak) {
            best = Some((id, x));
        }
    }
    let (id, peak) = best.ok_or_else(|| bad("empty candidate set"))?;
    let sum: f32 = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != mask)
        .map(|(_, x)| (x - peak).exp())
        .sum();
    Ok((id, sum.recip()))
}

impl CpuGraph {
    fn diffusion_hidden(&self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        if !matches!(
            self.arch,
            Arch::DREAM | Arch::LLADA | Arch::LLADA_MOE | Arch::RND1
        ) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "expected a diffusion language model",
            ));
        }
        if ids.is_empty() || ids.len() > self.context {
            return Err(bad("diffusion sequence length"));
        }
        let tokens: Vec<_> = ids.iter().copied().map(Input::Token).collect();
        self.encode(&tokens.iter().enumerate().collect::<Vec<_>>())
    }
    fn project_position(&self, x: &[f32]) -> Result<Vec<f32>> {
        let name = if self.w.has("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let row = self.w.product(name, x, None)?;
        if row.iter().any(|x| !x.is_finite()) {
            return Err(bad("diffusion logits"));
        }
        Ok(row)
    }
}

impl Model {
    /// Evaluate one bidirectional denoising pass. Rows are unshifted vocabulary logits.
    pub fn diffusion_logits(&self, ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        let g = self.graph.as_ref().ok_or_else(|| bad("missing graph"))?;
        g.diffusion_hidden(ids)?
            .iter()
            .map(|x| g.project_position(x))
            .collect()
    }

    /// Generate exactly `count` new token IDs, leaving the prompt unchanged.
    /// The mask token is excluded from predictions. Each round fills the most
    /// confident positions first. Set guidance to zero to skip the unconditional pass.
    /// Blocks must divide the suffix and the number of blocks must divide steps.
    pub fn diffusion_generate(
        &self,
        prompt: &[usize],
        mask: usize,
        count: usize,
        steps: usize,
        schedule: DiffusionSchedule,
        guidance: f32,
    ) -> Result<Vec<usize>> {
        let g = self.graph.as_ref().ok_or_else(|| bad("missing graph"))?;
        let (size, rounds) = schedule.plan(count, steps)?;
        let vocab = self.vocab().tokens().len();
        if prompt.len().saturating_add(count) > g.context
            || mask >= vocab
            || !guidance.is_finite()
            || guidance < 0.
            || prompt.iter().any(|&id| id >= vocab || id == mask)
        {
            return Err(bad("diffusion parameters"));
        }
        let file = self.gguf()?;
        let shift = match file
            .metadata
            .iter()
            .find(|(k, _)| *k == "diffusion.shift_logits")
            .map(|(_, v)| v)
        {
            Some(gguf::Value::Bool(b)) => *b,
            None => matches!(self.arch(), Arch::DREAM | Arch::RND1),
            _ => return Err(bad("diffusion.shift_logits")),
        };
        let mut ids = prompt.to_vec();
        ids.resize(prompt.len() + count, mask);
        for start in (prompt.len()..ids.len()).step_by(size) {
            let mut remaining = size;
            for step in 0..rounds {
                let take = schedule.transfer(step, rounds, remaining);
                if take == 0 {
                    continue;
                }
                let hidden = g.diffusion_hidden(&ids)?;
                let uncond = if guidance > 0. && !prompt.is_empty() {
                    let mut blank = ids.clone();
                    blank[..prompt.len()].fill(mask);
                    Some(g.diffusion_hidden(&blank)?)
                } else {
                    None
                };
                let mut ranked = Vec::with_capacity(remaining);
                for (pos, &token) in ids.iter().enumerate().skip(start).take(size) {
                    if token != mask {
                        continue;
                    }
                    let row = pos.saturating_sub(usize::from(shift));
                    let mut scores = g.project_position(&hidden[row])?;
                    if let Some(ref other) = uncond {
                        for (x, y) in scores.iter_mut().zip(g.project_position(&other[row])?) {
                            *x = y + (guidance + 1.) * (*x - y);
                        }
                    }
                    let (id, confidence) = candidate(&scores, mask)?;
                    ranked.push((pos, id, confidence));
                }
                ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
                for (pos, id, _) in ranked.into_iter().take(take) {
                    ids[pos] = id;
                }
                remaining -= take;
            }
        }
        Ok(ids.split_off(prompt.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confidence_and_transfer() {
        assert_eq!(candidate(&[1000., 1000., 2000.], 2).unwrap(), (0, 0.5));
        assert!(candidate(&[0., f32::NAN], 0).is_err());
        let block = DiffusionSchedule::Blocks(5);
        assert_eq!(block.plan(10, 6).unwrap(), (5, 3));
        assert_eq!(
            [0, 1, 2].map(|i| block.transfer(i, 3, 5 - i * 2)),
            [2, 2, 1]
        );
        let time = DiffusionSchedule::Timesteps(0.1);
        assert_eq!(time.transfer(0, 2, 5), 2);
        assert_eq!(time.transfer(1, 2, 3), 3);
    }
}
