//! Private Rust replay state. The RSR1 discriminator prevents confusion
//! with native KV payloads using the same top-level magic.
// mirrors: src/llama-context.cpp::state_get_data, state_set_data
use super::{Context, Input, Result, invalid};
use std::{collections::BTreeMap, io::Read, path::Path};
fn put(b: &mut Vec<u8>, n: usize) -> Result<()> {
    b.extend(
        u32::try_from(n)
            .map_err(|_| invalid("state size"))?
            .to_le_bytes(),
    );
    Ok(())
}
fn word(b: &mut &[u8]) -> Result<usize> {
    let mut a = [0; 4];
    b.read_exact(&mut a)?;
    Ok(u32::from_le_bytes(a) as usize)
}
fn header(seq: bool) -> &'static [u8] {
    if seq {
        b"GGSQ\x04\0\0\0RSR1"
    } else {
        b"GGSN\x0b\0\0\0RSR1"
    }
}
impl Context<'_> {
    fn snapshot(&self, only: Option<usize>) -> Result<Vec<u8>> {
        if only.is_some_and(|id| !self.seq.contains_key(&id)) {
            return Err(invalid("sequence"));
        }
        let mut b = header(only.is_some()).to_vec();
        b.extend(self.model.replay_id().to_le_bytes());
        put(&mut b, if only.is_some() { 1 } else { self.seq.len() })?;
        for (&id, s) in &self.seq {
            if only.is_some_and(|q| q != id) {
                continue;
            }
            put(&mut b, id)?;
            put(&mut b, s.history.len())?;
            for (pos, input) in &s.history {
                put(&mut b, *pos)?;
                match input {
                    Input::Token(t) => {
                        put(&mut b, 0)?;
                        put(&mut b, *t)?
                    }
                    Input::Embedding(v) => {
                        put(&mut b, v.len())?;
                        for a in v {
                            b.extend(a.to_le_bytes())
                        }
                    }
                }
            }
        }
        Ok(b)
    }
    fn restore(&mut self, b: &[u8], dst: Option<usize>) -> Result<()> {
        let mut b = b
            .strip_prefix(header(dst.is_some()))
            .ok_or_else(|| invalid("state header"))?;
        b = b
            .strip_prefix(&self.model.replay_id().to_le_bytes())
            .ok_or_else(|| invalid("model mismatch"))?;
        let count = word(&mut b)?;
        if count > self.params.n_seq_max || dst.is_some() && count != 1 {
            return Err(invalid("sequence count"));
        }
        let mut pending = BTreeMap::new();
        for _ in 0..count {
            let id = dst.unwrap_or(word(&mut b)?);
            let len = word(&mut b)?;
            if len == 0
                || len > self.params.n_ctx
                || id >= self.params.n_seq_max
                || pending.contains_key(&id)
            {
                return Err(invalid("sequence header"));
            }
            let mut rows = vec![];
            for _ in 0..len {
                let p = word(&mut b)?;
                let n = word(&mut b)?;
                let x = if n == 0 {
                    Input::Token(word(&mut b)?)
                } else {
                    if n > b.len() / 4 {
                        return Err(invalid("embedding length"));
                    }
                    let mut v = vec![];
                    for _ in 0..n {
                        v.push(f32::from_bits(word(&mut b)? as u32))
                    }
                    Input::Embedding(v)
                };
                rows.push((p, x));
            }
            pending.insert(id, self.rebuild(&rows)?);
        }
        if !b.is_empty() {
            return Err(invalid("trailing state bytes"));
        }
        if dst.is_none() {
            self.clear()
        }
        self.seq.extend(pending);
        self.invalidate();
        Ok(())
    }
    /// Serialize all sequence histories. Previous output buffers are transient.
    pub fn state_get(&self) -> Result<Vec<u8>> {
        self.snapshot(None)
    }
    /// Restore Rust replay state transactionally.
    pub fn state_set(&mut self, b: &[u8]) -> Result<()> {
        self.restore(b, None)
    }
    /// Serialize one sequence.
    pub fn state_seq_get(&self, id: usize) -> Result<Vec<u8>> {
        self.snapshot(Some(id))
    }
    /// Restore one sequence into the specified destination.
    pub fn state_seq_set(&mut self, id: usize, b: &[u8]) -> Result<()> {
        self.restore(b, Some(id))
    }
    /// Save all sequence histories.
    pub fn state_save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.state_get()?)
    }
    /// Load all sequence histories.
    pub fn state_load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.state_set(&std::fs::read(path)?)
    }
    /// Save one sequence.
    pub fn state_seq_save(&self, id: usize, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.state_seq_get(id)?)
    }
    /// Load one sequence.
    pub fn state_seq_load(&mut self, id: usize, path: impl AsRef<Path>) -> Result<()> {
        self.state_seq_set(id, &std::fs::read(path)?)
    }
}
