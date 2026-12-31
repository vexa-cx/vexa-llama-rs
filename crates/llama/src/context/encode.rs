//! Encoder rows form a separate bidirectional attention domain per sequence.
use super::{BTreeMap, BatchExt, Context, Error, ErrorKind, Output, Pooling, Result, invalid};
impl Context<'_> {
    /// Encode complete sequences, preserving selected output order across sequences.
    // mirrors: src/llama-context.cpp::encode
    pub fn encode(&mut self, batch: &BatchExt) -> Result<()> {
        let g = self.model.graph.as_ref().ok_or_else(|| invalid("graph"))?;
        if !g.is_encoder() || batch.rows.is_empty() || batch.rows.len() > self.params.n_batch {
            return Err(invalid("encoder batch"));
        }
        let mut groups = BTreeMap::<usize, Vec<_>>::new();
        for (i, row) in batch.rows.iter().enumerate() {
            if row.sequences.is_empty() {
                return Err(invalid("no sequence"));
            }
            for (j, &id) in row.sequences.iter().enumerate() {
                if id >= self.params.n_seq_max || row.sequences[..j].contains(&id) {
                    return Err(invalid("sequence ID"));
                }
                let rows = groups.entry(id).or_default();
                let pos = row.position.unwrap_or(rows.len());
                if pos >= self.params.n_ctx || rows.len() >= self.params.n_ctx {
                    return Err(invalid("encoder context full"));
                }
                rows.push(((pos, &row.input), (i, j), row.output));
            }
        }
        let mut out = BTreeMap::new();
        let mut pool = BTreeMap::new();
        for (id, rows) in groups {
            if self.abort.as_ref().is_some_and(|cb| cb()) {
                return Err(Error::new(ErrorKind::Interrupted, "encoding cancelled"));
            }
            let inputs: Vec<_> = rows.iter().map(|r| r.0).collect();
            let states = g.encode(&inputs)?;
            let first = inputs
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.0)
                .unwrap()
                .0;
            let last = inputs
                .iter()
                .enumerate()
                .max_by_key(|(_, r)| r.0)
                .unwrap()
                .0;
            let pooled = match self.params.pooling {
                Pooling::None => None,
                Pooling::Mean => {
                    let mut y = vec![0.; states[0].len()];
                    for state in &states {
                        for (a, b) in y.iter_mut().zip(state) {
                            *a += b
                        }
                    }
                    for a in &mut y {
                        *a /= states.len() as f32
                    }
                    Some(y)
                }
                Pooling::Cls => Some(states[first].clone()),
                Pooling::Last => Some(states[last].clone()),
                Pooling::Rank => Some(g.rank(states[first].clone())?),
            };
            if let Some(y) = pooled {
                pool.insert(id, y);
            }
            for ((_, key, selected), embedding) in rows.into_iter().zip(states) {
                if selected {
                    out.insert(
                        key,
                        Output {
                            seq: id,
                            embedding,
                            logits: vec![],
                        },
                    );
                }
            }
        }
        self.out = out.into_values().collect();
        self.pool = pool;
        Ok(())
    }
}
