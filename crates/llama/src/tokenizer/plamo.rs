//! PLaMo scores Unicode pieces from right to left. The shared byte trie
//! enumerates matching prefixes at each code point. Equal scores prefer
//! longer pieces, matching the reference's decreasing prefix order.
use super::{Config, Result, Vocab, VocabType, bad, flags};
use crate::Token;

// mirrors: src/llama-vocab.cpp::llm_tokenizer_plamo2::build
impl Config {
    pub(crate) fn init_plamo(&mut self, tokens: &[Token]) -> Result<()> {
        self.byte_ids = vec![0; 256];
        for (id, t) in tokens.iter().enumerate() {
            let s = std::str::from_utf8(&t.text).map_err(|_| bad("PLaMo token"))?;
            if t.kind == 6 {
                let hex = s
                    .strip_prefix("<0x")
                    .and_then(|v| v.strip_suffix('>'))
                    .filter(|v| v.len() == 2 && v.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or_else(|| bad("PLaMo byte"))?;
                let b = u8::from_str_radix(hex, 16).map_err(|_| bad("PLaMo byte"))?;
                self.byte_ids[b as usize] = id;
            } else if t.score.is_finite() {
                self.trie.insert(&t.text, id)?
            }
        }
        if let Some(b) = self.byte_ids.iter().position(|&id| id == 0) {
            return Err(bad(&format!("PLaMo byte <0x{b:02X}>")));
        }
        Ok(())
    }
}
impl Vocab {
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_plamo2::encode_cpts
    fn segment(&self, text: &str, out: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        let mut path = vec![(0i64, 0, None); text.len() + 1];
        for (i, c) in text.char_indices().rev() {
            let end = i + c.len_utf8();
            let mut best = (path[end].0 - 10_000_000, end, None);
            self.config.trie.prefixes(&text.as_bytes()[i..], |len, id| {
                let score = (self.tokens()[id].score * 10000.).round() as i32;
                if score > -20_000_000 {
                    let total = path[i + len].0 + i64::from(score);
                    if total >= best.0 {
                        best = (total, i + len, Some(id))
                    }
                }
            });
            path[i] = best;
        }
        let mut i = 0;
        while i < text.len() {
            let (_, next, id) = path[i];
            if let Some(id) = id {
                out.push(id)
            } else {
                out.extend(
                    text.as_bytes()[i..next]
                        .iter()
                        .map(|&b| self.config.byte_ids[b as usize]),
                )
            }
            i = next;
        }
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_plamo2::encode
    pub(super) fn plamo(&self, text: &str, out: &mut Vec<usize>) {
        if self.kind() == VocabType::Plamo2 {
            return self.segment(text.strip_prefix('\u{feff}').unwrap_or(text), out);
        }
        let mut cuts = vec![false; text.len() + 1];
        let mut i = 0;
        while let Some(pos) = text[i..].find("<|plamo:") {
            i += pos;
            let body = i + 8;
            let mut end = body;
            for c in text[body..].chars().take(64) {
                if matches!(c, '|' | '\u{1c}'..='\u{1f}') || flags(c) & 256 != 0 {
                    break;
                }
                end += c.len_utf8();
            }
            if text[end..].starts_with("|>") {
                cuts[i] = true;
                i = end + 2;
                cuts[i] = true;
            } else {
                i = body
            }
        }
        let mut chars = text.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let mut count = 1;
            while chars.next_if(|&(j, x)| x == c && !cuts[j]).is_some() {
                count += 1
            }
            if (c != '\n' && count >= 4) || (c == ' ' && count >= 2) {
                cuts[start] = true;
                cuts[start + count * c.len_utf8()] = true;
            }
        }
        let mut start = 0;
        for (i, c) in text.char_indices() {
            let boundary = c == '\u{ee00}';
            if cuts[i] || boundary {
                self.segment(&text[start..i], out);
                start = if boundary { i + c.len_utf8() } else { i };
            }
        }
        self.segment(&text[start..], out)
    }
}
