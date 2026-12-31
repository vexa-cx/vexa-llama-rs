// mirrors: src/models/vllm-decision2.cpp::build_head and decision2_get_rows
use super::{Weights, add, bad, dot, encoder::gelu_erf, rms};
use crate::Model;
use std::io::{Error, ErrorKind, Result};

pub(super) fn validate(w: &Weights, d: usize) -> Result<()> {
    let h = *w
        .get("decision.key.weight")?
        .dims
        .get(1)
        .filter(|&&n| n > 0)
        .ok_or_else(|| bad("decision width"))?;
    for name in ["key", "query", "option_mlp", "query_mlp"] {
        w.expect(&format!("decision.{name}.weight"), &[d, h])?;
    }
    for role in ["query", "option"] {
        for param in ["weight", "bias"] {
            w.expect(&format!("decision.{role}_norm.{param}"), &[d])?;
        }
    }
    w.expect("decision.option_mlp.bias", &[h])?;
    w.expect("decision.scorer_out.weight", &[h, 1])?;
    Ok(())
}

impl Model {
    /// Score answer options in a single token sequence with vLLM Decision2.
    /// Each index identifies the last token of its span, starting at zero.
    /// Returns one raw score per option in the supplied order.
    pub fn decision_scores(
        &self,
        ids: &[usize],
        question: usize,
        options: &[usize],
        flash: bool,
    ) -> Result<Vec<f32>> {
        let g = self.graph.as_ref().ok_or_else(|| bad("missing graph"))?;
        let eps = g
            .decision_eps
            .ok_or_else(|| Error::new(ErrorKind::Unsupported, "expected Decision2"))?;
        let mut rows = std::collections::BTreeMap::new();
        if ids.len() > g.context
            || question >= ids.len()
            || options.is_empty()
            || options
                .iter()
                .any(|&i| i >= ids.len() || i == question || rows.insert(i, Vec::new()).is_some())
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid decision span ends",
            ));
        }
        rows.insert(question, Vec::new());
        let mut session = g.session(flash);
        for (i, &id) in ids.iter().enumerate() {
            let (_, mut x) = session.forward(Some(id), &[], i)?;
            if let Some(row) = rows.get_mut(&i) {
                let role = if i == question { "query" } else { "option" };
                let n = x.len();
                let mean = x.iter().sum::<f32>() / n as f32;
                for v in &mut x {
                    *v -= mean;
                }
                rms(
                    &mut x,
                    eps,
                    g.w.expect(&format!("decision.{role}_norm.weight"), &[n])?,
                );
                add(
                    &mut x,
                    g.w.expect(&format!("decision.{role}_norm.bias"), &[n])?,
                )?;
                *row = x;
            }
        }
        let project = |key: &str, x: &[f32]| g.w.linear(&format!("decision.{key}"), x, None);
        let q = project("query", &rows[&question])?;
        let query_mlp = project("query_mlp", &rows[&question])?;
        options
            .iter()
            .map(|i| {
                let key = project("key", &rows[i])?;
                let mut mlp = project("option_mlp", &rows[i])?;
                add(&mut mlp, &query_mlp)?;
                for x in &mut mlp {
                    *x = gelu_erf(*x);
                }
                let score =
                    dot(&key, &q) / (q.len() as f32).sqrt() + project("scorer_out", &mlp)?[0];
                if !score.is_finite() {
                    return Err(bad("decision score"));
                }
                Ok(score)
            })
            .collect()
    }
}
