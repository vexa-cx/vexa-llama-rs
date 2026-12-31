//! Sequence editing by deterministic replay, including recurrent layers.
// mirrors: src/llama-kv-cache.cpp::seq_rm, seq_cp, seq_keep, seq_add, seq_div
use super::{Context, Input, Result, Sequence, invalid};
use std::ops::Range;
impl<'a> Context<'a> {
    pub(super) fn invalidate(&mut self) {
        self.out.clear();
        self.pool.clear()
    }
    pub(super) fn rebuild(&self, rows: &[(usize, Input)]) -> Result<Sequence<'a>> {
        let mut s = Sequence {
            session: self.model.session(self.params.flash_attn)?,
            history: vec![],
        };
        if rows.len() > self.params.n_ctx {
            return Err(invalid("sequence length"));
        }
        for (p, x) in rows {
            if *p >= self.params.n_ctx {
                return Err(invalid("position"));
            }
            s.append(*p, x)?;
        }
        Ok(s)
    }
    fn replace(&mut self, id: usize, rows: &[(usize, Input)]) -> Result<()> {
        if id >= self.params.n_seq_max {
            return Err(invalid("sequence"));
        }
        if rows.is_empty() {
            self.seq.remove(&id);
        } else {
            let s = self.rebuild(rows)?;
            self.seq.insert(id, s);
        }
        self.invalidate();
        Ok(())
    }
    /// Remove all sequences and outputs.
    pub fn clear(&mut self) {
        self.seq.clear();
        self.invalidate()
    }
    /// Earliest position.
    pub fn pos_min(&self, id: usize) -> Option<usize> {
        Some(self.seq.get(&id)?.history.first()?.0)
    }
    /// Latest position.
    pub fn pos_max(&self, id: usize) -> Option<usize> {
        Some(self.seq.get(&id)?.history.last()?.0)
    }
    /// Keep a single sequence.
    pub fn seq_keep(&mut self, id: usize) -> Result<()> {
        if !self.seq.contains_key(&id) {
            return Err(invalid("sequence"));
        }
        self.seq.retain(|&k, _| k == id);
        self.invalidate();
        Ok(())
    }
    /// Copy the selected positions into a destination, replacing its history.
    pub fn seq_cp(&mut self, src: usize, dst: usize, range: Range<usize>) -> Result<()> {
        let s = self.seq.get(&src).ok_or_else(|| invalid("source"))?;
        let rows: Vec<_> = s
            .history
            .iter()
            .filter(|(p, _)| range.contains(p))
            .cloned()
            .collect();
        self.replace(dst, &rows)
    }
    fn adjust(
        &mut self,
        id: usize,
        range: Range<usize>,
        f: impl Fn(usize) -> Result<Option<usize>>,
    ) -> Result<()> {
        let mut rows = vec![];
        for (p, x) in &self
            .seq
            .get(&id)
            .ok_or_else(|| invalid("sequence"))?
            .history
        {
            if let Some(pos) = if range.contains(p) { f(*p)? } else { Some(*p) } {
                rows.push((pos, x.clone()))
            }
        }
        self.replace(id, &rows)
    }
    /// Delete positions in a half-open range.
    pub fn seq_rm(&mut self, id: usize, range: Range<usize>) -> Result<()> {
        self.adjust(id, range, |_| Ok(None))
    }
    /// Whether the context supports shifting positions by replay.
    pub fn can_shift(&self) -> bool {
        true
    }
    /// Shift positions and drop negative results. Non-monotone positions are rejected.
    pub fn seq_add(&mut self, id: usize, range: Range<usize>, shift: isize) -> Result<()> {
        self.adjust(id, range, |p| match p.checked_add_signed(shift) {
            None if shift >= 0 => Err(invalid("position overflow")),
            v => Ok(v),
        })
    }
    /// Compress positions by integer division.
    pub fn seq_div(&mut self, id: usize, range: Range<usize>, divisor: usize) -> Result<()> {
        if divisor == 0 {
            return Err(invalid("divisor"));
        }
        self.adjust(id, range, |p| Ok(Some(p / divisor)))
    }
}
