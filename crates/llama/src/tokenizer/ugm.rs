//! SentencePiece unigram normalization and maximum-score segmentation.
//! The GGUF charsmap contains a little-endian table length, packed Darts
//! nodes and a pool of NUL-terminated UTF-8 replacements.
use super::{Result, TOKENIZER_PRECOMPILED_CHARSMAP, Value, Vocab, bad};

#[derive(Default)]
pub(super) struct Map {
    nodes: Vec<u32>,
    pool: Vec<u8>,
}
fn invalid() -> std::io::Error {
    bad(TOKENIZER_PRECOMPILED_CHARSMAP)
}
impl Map {
    pub(super) fn load(value: Option<&Value<'_>>) -> Result<Self> {
        let Some(value) = value else {
            return Ok(Self::default());
        };
        let Value::Array(0, values) = value else {
            return Err(invalid());
        };
        if values.is_empty() {
            return Ok(Self::default());
        }
        let bytes = values
            .iter()
            .map(|v| match v {
                Value::U8(b) => Ok(*b),
                _ => Err(invalid()),
            })
            .collect::<Result<Vec<_>>>()?;
        let (header, data) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
        let len = u32::from_le_bytes(*header) as usize;
        let (table, pool) = data.split_at_checked(len).ok_or_else(invalid)?;
        if len % 4 != 0 {
            return Err(invalid());
        }
        let nodes = table
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        Ok(Self {
            nodes,
            pool: pool.to_vec(),
        })
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_ugm_session::normalize_prefix
    fn prefix<'a>(&'a self, text: &'a str) -> Result<(usize, &'a str)> {
        let base = |node: u32| ((node >> 10) << ((node & 512) >> 6)) as usize;
        let mut best = None;
        if let Some(&root) = self.nodes.first() {
            let mut cursor = base(root);
            for (i, b) in text.bytes().take_while(|b| *b != 0).enumerate() {
                cursor ^= usize::from(b);
                let node = *self.nodes.get(cursor).ok_or_else(invalid)?;
                if node & 0x800000ff != u32::from(b) {
                    break;
                }
                cursor ^= base(node);
                if node & 256 != 0 {
                    let offset = self.nodes.get(cursor).ok_or_else(invalid)? & 0x7fffffff;
                    best = Some((i + 1, offset as usize));
                }
            }
        }
        if let Some((n, start)) = best {
            if !text.is_char_boundary(n) {
                return Err(invalid());
            }
            let tail = self.pool.get(start..).ok_or_else(invalid)?;
            let end = tail.iter().position(|&b| b == 0).ok_or_else(invalid)?;
            return Ok((n, std::str::from_utf8(&tail[..end]).map_err(|_| invalid())?));
        }
        let n = text.chars().next().ok_or_else(invalid)?.len_utf8();
        Ok((n, &text[..n]))
    }
}
impl Vocab {
    fn normalize_ugm(&self, mut text: &str) -> Result<String> {
        let cfg = &self.config;
        let mut prefix = cfg.prefix;
        let mut inside = false;
        let mut result = String::with_capacity(text.len());
        while !text.is_empty() {
            let (n, piece) = cfg.map.prefix(text)?;
            for c in piece.chars() {
                if c == ' ' {
                    inside = false;
                    if !cfg.merge_ws {
                        result.push('▁')
                    }
                } else {
                    if !inside && (prefix || cfg.merge_ws) {
                        result.push('▁');
                        prefix = false
                    }
                    inside = true;
                    result.push(c)
                }
            }
            text = &text[n..];
        }
        Ok(result)
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_ugm_session::tokenize
    pub(super) fn unigram(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        let canonical = self.config.nfc.then(|| super::nfc::normalize(text));
        let input = self.normalize_ugm(canonical.as_deref().unwrap_or(text))?;
        let cfg = &self.config;
        let mut path = vec![(f64::NEG_INFINITY, 0, 0); input.len() + 1];
        path[0].0 = 0.;
        let penalty = if cfg.min_score == f32::MAX {
            -10.
        } else {
            cfg.min_score - 10.
        };
        for (start, ch) in input.char_indices() {
            let score = path[start].0;
            let mut single = false;
            let mut update = |len: usize, id, delta: f32| {
                let entry = &mut path[start + len];
                let candidate = score + f64::from(delta);
                if candidate > entry.0 {
                    *entry = (candidate, start, id)
                }
            };
            cfg.trie.prefixes(&input.as_bytes()[start..], |len, id| {
                let t = &self.tokens()[id];
                single |= len == ch.len_utf8();
                update(len, id, if t.kind == 4 { 0. } else { t.score });
            });
            if !single {
                update(ch.len_utf8(), cfg.unk, penalty)
            }
        }
        let initial = out.len();
        let mut end = input.len();
        while end != 0 {
            let (score, start, id) = path[end];
            if !score.is_finite() || id >= self.tokens().len() {
                return Err(bad("UGM path"));
            }
            if id != cfg.unk || out.len() == initial || out.last() != Some(&id) {
                out.push(id)
            }
            end = start;
        }
        out[initial..].reverse();
        Ok(())
    }
}
