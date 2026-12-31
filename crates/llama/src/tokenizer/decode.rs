use super::{Result, Vocab, VocabType, bad};

impl Vocab {
    // mirrors: src/llama-vocab.cpp::token_to_piece
    /// Decode one piece. Individual pieces can contain incomplete UTF-8.
    pub fn token_to_piece(&self, id: usize, special: bool) -> Result<Vec<u8>> {
        let t = self.tokens().get(id).ok_or_else(|| bad("token id"))?;
        if self.kind() == VocabType::Rwkv {
            return super::rwkv::unescape(&t.text);
        }
        if self.kind() == VocabType::Test {
            return Ok(format!("{id:x}").into_bytes());
        }
        if matches!(self.kind(), VocabType::Plamo2 | VocabType::Plamo3)
            && !matches!(t.kind, 2 | 3 | 6)
        {
            return Ok(t.text.clone());
        }
        match t.kind {
            2 | 3 if !special => return Ok(vec![]),
            2..=4 => return Ok(t.text.to_vec()),
            5 => return Ok(vec![]),
            _ => {}
        }
        let raw = std::str::from_utf8(&t.text).map_err(|_| bad("token text"))?;
        if t.kind == 6 {
            let hex = raw
                .strip_prefix("<0x")
                .and_then(|x| x.strip_suffix('>'))
                .ok_or_else(|| bad("byte"))?;
            return Ok(vec![u8::from_str_radix(hex, 16).map_err(|_| bad("byte"))?]);
        }
        match self.kind() {
            VocabType::Bpe if self.config.pre != b"gemma4" => raw
                .chars()
                .map(|ch| match ch as u32 {
                    33..=126 | 161..=172 | 174..=255 => Ok(ch as u8),
                    256..=288 => Ok((ch as u32 - 256) as u8),
                    289..=322 => Ok((ch as u32 - 162) as u8),
                    323 => Ok(173),
                    _ => Err(bad("BPE character")),
                })
                .collect(),
            VocabType::Spm | VocabType::Wpm | VocabType::Ugm | VocabType::Bpe => {
                Ok(raw.replace('▁', " ").into_bytes())
            }
            _ => Err(std::io::Error::other("unsupported decoder")),
        }
    }

    /// Render pieces as bytes, optionally dropping configured boundaries and
    /// optionally including control spellings in the remaining sequence.
    pub fn detokenize(
        &self,
        mut ids: &[usize],
        remove_special: bool,
        special: bool,
    ) -> Result<Vec<u8>> {
        let c = &self.config;
        let mut trim = c.prefix;
        if remove_special {
            if !ids.is_empty() && ids.first().copied() == c.bos {
                ids = &ids[1..];
                trim = c.first;
            }
            if !ids.is_empty() && ids.last().copied() == c.end {
                ids = &ids[..ids.len() - 1];
            }
        }
        let mut out = Vec::new();
        for &id in ids {
            let b = self.token_to_piece(id, special)?;
            if trim && b.first() == Some(&b' ') {
                out.extend_from_slice(&b[1..])
            } else {
                out.extend_from_slice(&b)
            }
            trim = trim && c.first && b.is_empty();
        }
        if c.clean {
            let mut cleaned = Vec::new();
            let mut rest = out.as_slice();
            while let Some((&ch, tail)) = rest.split_first() {
                rest = tail;
                if ch == b' ' {
                    if tail.starts_with(b"' ") {
                        cleaned.push(b'\'');
                        rest = &tail[2..];
                        continue;
                    }
                    if matches!(tail.first(), Some(b'!' | b'?' | b'.' | b','))
                        || ["'s", "'m", "'re", "'ve"]
                            .iter()
                            .any(|s| tail.starts_with(s.as_bytes()))
                    {
                        continue;
                    }
                }
                cleaned.push(ch);
            }
            return Ok(cleaned);
        }
        Ok(out)
    }
}
