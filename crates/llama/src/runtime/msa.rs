//! Position-block selection for MiniMax M3 single-stream decoding.
// mirrors: src/models/minimax-m3.cpp::graph and llm_graph_input_msa
use super::{CpuGraph, Entry, Layer, Result, dot};
pub(super) struct Index {
    pub width: usize,
    pub block: usize,
    pub top: usize,
    pub local: usize,
}
impl Index {
    pub fn select(
        &self,
        g: &CpuGraph,
        l: &Layer,
        x: &[f32],
        history: (&[Entry], &[usize]),
        pos: usize,
        key: &mut Vec<f32>,
    ) -> Result<Vec<Vec<bool>>> {
        let (cache, positions) = history;
        let project = |kind: &str| -> Result<Vec<f32>> {
            let base = format!("{}.indexer.{kind}", l.prefix);
            let mut v = g.w.linear(&format!("{base}_proj"), x, None)?;
            g.rotate_width(&mut v, &format!("{base}_norm.weight"), pos, l, self.width)?;
            Ok(v)
        };
        let queries = project("q")?;
        key.extend(project("k")?);
        let mut masks = Vec::new();
        for q in queries.chunks_exact(self.width) {
            let mut blocks = std::collections::BTreeMap::<usize, f32>::new();
            let mut ids = Vec::with_capacity(cache.len() + 1);
            for (k, t) in cache
                .iter()
                .map(|e| e.k.as_slice())
                .chain([key.as_slice()])
                .zip(positions.iter().copied().chain([pos]))
            {
                let id = t / self.block;
                ids.push(id);
                let score = dot(q, &k[k.len() - self.width..]);
                let best = blocks.entry(id).or_insert(f32::NEG_INFINITY);
                *best = best.max(score);
            }
            let mut ranked: Vec<_> = blocks.into_iter().collect();
            for (id, s) in &mut ranked {
                if (pos / self.block).saturating_sub(*id) < self.local {
                    *s += 1e30;
                }
            }
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let selected: std::collections::BTreeSet<_> =
                ranked.iter().take(self.top).map(|p| p.0).collect();
            masks.push(ids.iter().map(|id| selected.contains(id)).collect());
        }
        Ok(masks)
    }
}
