//! Byte matching for RWKV. Node indices keep deep tries non-recursive.
use super::{HashMap, Result, bad};

pub(crate) fn unescape(raw: &[u8]) -> Result<Vec<u8>> {
    let mut bytes = raw.iter().copied();
    let mut out = Vec::with_capacity(raw.len());
    while let Some(b) = bytes.next() {
        if b != b'\\' {
            out.push(b);
            continue;
        }
        let mut next = || bytes.next().ok_or_else(|| bad("RWKV escape"));
        out.push(match next()? {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'x' => {
                let mut digit = || {
                    (next()? as char)
                        .to_digit(16)
                        .ok_or_else(|| bad("RWKV hex digit"))
                };
                (digit()? * 16 + digit()?) as u8
            }
            other => other,
        });
    }
    Ok(out)
}

#[derive(Default)]
pub(crate) struct Trie {
    edges: HashMap<(usize, u8), usize>,
    ids: Vec<Option<usize>>,
}
impl Trie {
    pub(crate) fn insert(&mut self, raw: &[u8], id: usize) -> Result<()> {
        let mut node = 0;
        for &b in raw {
            node = *self.edges.entry((node, b)).or_insert_with(|| {
                self.ids.push(None);
                self.ids.len()
            });
        }
        if node == 0 {
            return Err(bad("empty token"));
        }
        self.ids[node - 1] = Some(id);
        Ok(())
    }
    pub(super) fn prefixes(&self, input: &[u8], mut visit: impl FnMut(usize, usize)) {
        let mut node = 0;
        for (i, &b) in input.iter().enumerate() {
            let Some(&next) = self.edges.get(&(node, b)) else {
                break;
            };
            node = next;
            if let Some(id) = self.ids[node - 1] {
                visit(i + 1, id)
            }
        }
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_rwkv_session::tokenize
    pub(super) fn tokenize(
        &self,
        mut input: &[u8],
        unk: usize,
        count: usize,
        out: &mut Vec<usize>,
    ) -> Result<()> {
        while !input.is_empty() {
            let mut node = 0;
            let mut best = (1, unk);
            for (i, &b) in input.iter().enumerate() {
                let Some(&next) = self.edges.get(&(node, b)) else {
                    break;
                };
                node = next;
                if let Some(id) = self.ids[node - 1] {
                    best = (i + 1, id)
                }
            }
            if best.1 >= count {
                return Err(bad("RWKV unknown token"));
            }
            out.push(best.1);
            input = &input[best.0..];
        }
        Ok(())
    }
}
