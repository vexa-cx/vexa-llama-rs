// mirrors: src/models/granite-switch.cpp
use super::{Result, Weights, add, bad};

pub(super) struct Router {
    pub tokens: Vec<(usize, usize)>,
    pub rank: usize,
    pub gain: f32,
}

impl Router {
    // All keys have one of two scores. Factor exp(gain) out of
    // the softmax and retain prefix statistics for cache truncation.
    pub fn route(&self, token: usize, history: &[(usize, u64)]) -> (usize, usize, (usize, u64)) {
        let (mut active, mut sum) = history.last().copied().unwrap_or_default();
        let mut input = token;
        if let Some(i) = self.tokens.iter().rposition(|pair| pair.0 == token) {
            input = self.tokens[i].1;
            active += 1;
            sum += (i + 1) as u64;
        }
        let inactive = history.len() + 1 - active;
        let slot = if active == 0 {
            0
        } else {
            let z = active as f64 + inactive as f64 * (-2. * self.gain as f64).exp();
            ((sum as f64 / z) as f32).round() as usize
        };
        (input, slot, (active, sum))
    }

    pub fn validate(
        &self,
        w: &Weights,
        p: &str,
        d: usize,
        q: usize,
        k: usize,
        ff: usize,
    ) -> Result<()> {
        for (name, input, output) in [
            ("attn_q", d, q),
            ("attn_k", d, k),
            ("attn_v", d, k),
            ("attn_output", q, d),
            ("ffn_up", d, ff),
            ("ffn_gate", d, ff),
            ("ffn_down", ff, d),
        ] {
            let slots = self.tokens.len() + 1;
            w.expect(&format!("{p}.{name}.lora_a"), &[input, self.rank, slots])?;
            w.expect(&format!("{p}.{name}.lora_b"), &[self.rank, output, slots])?;
        }
        Ok(())
    }
}
impl Weights {
    pub(super) fn adapt(&self, name: &str, x: &[f32], slot: usize, y: &mut [f32]) -> Result<()> {
        let a = self.product(&format!("{name}.lora_a"), x, Some(slot))?;
        let delta = self.product(&format!("{name}.lora_b"), &a, Some(slot))?;
        if y.len() != delta.len() {
            return Err(bad(name));
        }
        add(y, &delta)
    }
}

#[test]
fn router_matches_causal_softmax() {
    for gain in [0.2, 1.0, 15.] {
        let r = Router {
            tokens: vec![(8, 3), (9, 3)],
            rank: 2,
            gain,
        };
        let mut history = vec![];
        let mut keys = vec![];
        for id in [5, 8, 7, 9, 8, 6, 9, 9, 1, 1, 1] {
            let (sub, slot, state) = r.route(id, &history);
            let value = match id {
                8 => 1.,
                9 => 2.,
                _ => 0.,
            };
            keys.push((if value == 0. { -gain } else { gain }, value));
            let max = keys.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
            let mass: f32 = keys.iter().map(|p| (p.0 - max).exp()).sum();
            let expected: f32 = keys.iter().map(|p| (p.0 - max).exp() * p.1).sum();
            assert_eq!(sub, if value > 0. { 3 } else { id });
            assert_eq!(slot, (expected / mass).round() as usize);
            history.push(state);
        }
    }
}
