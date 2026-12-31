//! Text segmentation following src/llama-vocab.cpp.
use crate::Vocab;
use gguf::{Value, keys::*};
use std::{
    collections::HashMap,
    io::{Error, ErrorKind, Result},
};
/// Tokenizer family corresponding to llama_vocab_type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum VocabType {
    /// No token table.
    None = 0,
    /// SentencePiece.
    Spm = 1,
    /// WordPiece.
    Wpm = 3,
    /// Byte pair encoding.
    Bpe = 2,
    /// Unigram.
    Ugm = 4,
    /// RWKV greedy trie.
    Rwkv = 5,
    /// Synthetic test vocabulary.
    Test = 7,
    /// PLaMo 2.
    Plamo2 = 6,
    /// PLaMo 3.
    Plamo3 = 8,
    /// Metadata not recognized by this port.
    Unknown = -1,
}
fn bad(key: &str) -> Error {
    Error::new(
        ErrorKind::InvalidData,
        format!("invalid tokenizer field {key}"),
    )
}
pub(crate) struct Config {
    pub(crate) trie: rwkv::Trie,
    byte_ids: Vec<usize>,
    pub(crate) min_score: f32,
    map: ugm::Map,
    merge_ws: bool,
    nfc: bool,
    pub(crate) kind: VocabType,
    clean: bool,
    lower: bool,
    strip: bool,
    prefix: bool,
    first: bool,
    bos: Option<usize>,
    end: Option<usize>,
    unk: usize,
    pre: Vec<u8>,
    merges: HashMap<Vec<u8>, usize>,
    max: usize,
    pub(crate) specials: Vec<usize>,
}
// mirrors: src/llama-vocab.cpp::llama_vocab::impl::load (BPE defaults)
fn llama3(pre: &[u8]) -> bool {
    matches!(
        pre,
        b"llama3"
            | b"llama-v3"
            | b"llama-bpe"
            | b"falcon3"
            | b"falcon-h1"
            | b"midm-2.0"
            | b"jina-v5-nano"
            | b"lfm2"
    )
}
fn clean_bpe(pre: &[u8]) -> bool {
    (llama3(pre) && pre != b"lfm2")
        || matches!(
            pre,
            b"" | b"default"
                | b"falcon"
                | b"mpt"
                | b"starcoder"
                | b"gpt-2"
                | b"phi-2"
                | b"jina-es"
                | b"jina-de"
                | b"gigachat"
                | b"jina-v2-es"
                | b"jina-v2-de"
                | b"a.x-4.0"
                | b"mellum"
                | b"modern-bert"
                | b"jina-v1-en"
                | b"jina-v2-code"
                | b"roberta-bpe"
                | b"refact"
                | b"stablelm2"
                | b"olmo"
                | b"smaug-bpe"
                | b"jais"
                | b"codeshell"
                | b"bloom"
                | b"gpt3-finnish"
                | b"exaone"
                | b"exaone-moe"
                | b"minerva-7b"
                | b"megrez"
                | b"nemotron-3.5-embed"
        )
}
impl Config {
    pub(crate) fn load(file: &gguf::Model<'_>) -> Result<Self> {
        let get = |key: &str| file.metadata.iter().find(|x| x.0 == key).map(|x| &x.1);
        let bytes = |key: &str| match get(key) {
            Some(Value::Bytes(x)) => Ok(*x),
            None => Ok(&[][..]),
            _ => Err(bad(key)),
        };
        let flag = |key: &str, default: bool| match get(key) {
            Some(Value::Bool(v)) => Ok(*v),
            None => Ok(default),
            _ => Err(bad(key)),
        };
        let id = |key: &str, default: usize| match get(key) {
            Some(Value::U32(v)) => Ok(*v as usize),
            None => Ok(default),
            _ => Err(bad(key)),
        };
        use VocabType::{Bpe, Plamo2, Plamo3, Rwkv, Spm, Test, Ugm, Unknown, Wpm};
        let kind = match bytes(TOKENIZER_MODEL)? {
            b"none" | b"no_vocab" => VocabType::None,
            b"bert" => Wpm,
            b"llama" => Spm,
            b"gpt2" | b"gemma4" | b"hybriddna" | b"whitespace" => Bpe,
            b"t5" => Ugm,
            b"rwkv" => Rwkv,
            b"test" => Test,
            b"plamo2" => Plamo2,
            b"plamo3" => Plamo3,
            _ => Unknown,
        };
        let lower = flag(TOKENIZER_NORMALIZER_LOWERCASE, true)?;
        let mut merges = HashMap::new();
        if let Some(Value::Array(8, ranks)) = get(TOKENIZER_MERGES) {
            for (rank, v) in ranks.iter().enumerate() {
                if let Value::Bytes(pair) = v {
                    merges.entry(pair.to_vec()).or_insert(rank);
                }
            }
        }
        let scheme = bytes(TOKENIZER_METASPACE_PREPEND_SCHEME)?;
        let pre = if bytes(TOKENIZER_MODEL)? == b"gemma4" {
            b"gemma4".to_vec()
        } else {
            bytes(TOKENIZER_PRE)?.to_vec()
        };
        let bos = if kind == Wpm {
            Some(id(TOKENIZER_CLS_ID, id(TOKENIZER_BOS_ID, 101)?)?)
        } else if flag(
            TOKENIZER_ADD_BOS,
            kind == Spm
                || llama3(&pre)
                || matches!(
                    pre.as_slice(),
                    b"chameleon" | b"nemotron-3.5-embed" | b"tekken" | b"pixtral" | b"gemma4"
                ),
        )? {
            Some(id(
                TOKENIZER_BOS_ID,
                if matches!(kind, Spm | Plamo2 | Plamo3) {
                    1
                } else {
                    11
                },
            )?)
        } else {
            Option::None
        };
        let end = if kind == Wpm {
            Some(id(TOKENIZER_SEP_ID, 102)?)
        } else if flag(TOKENIZER_ADD_EOS, kind == Ugm)? {
            Some(id(
                TOKENIZER_EOS_ID,
                match kind {
                    Spm | Plamo2 | Plamo3 => 2,
                    Ugm => 1,
                    _ => 11,
                },
            )?)
        } else {
            Option::None
        };
        Ok(Self {
            trie: Default::default(),
            byte_ids: vec![],
            min_score: f32::MAX,
            map: if kind == Ugm {
                ugm::Map::load(get(TOKENIZER_PRECOMPILED_CHARSMAP))?
            } else {
                Default::default()
            },
            merge_ws: kind == Ugm && flag(TOKENIZER_REMOVE_EXTRA_WS, false)?,
            nfc: kind == Ugm && flag(TOKENIZER_NORMALIZER_NFC, false)?,
            kind,
            clean: flag(
                TOKENIZER_CLEAN_SPACES,
                kind == Wpm || (kind == Bpe && clean_bpe(&pre)),
            )?,
            lower,
            strip: flag(TOKENIZER_NORMALIZER_STRIP_ACCENTS, lower)?,
            prefix: scheme != b"never" && flag(TOKENIZER_ADD_PREFIX, kind == Spm)?,
            first: scheme == b"first",
            bos,
            end,
            unk: id(
                TOKENIZER_UNK_ID,
                match kind {
                    Wpm => 100,
                    Ugm => 2,
                    Rwkv => usize::MAX,
                    _ => 0,
                },
            )?,
            pre,
            merges,
            specials: vec![],
            max: match get(TOKENIZER_LIST) {
                Some(Value::Array(_, v)) => v
                    .iter()
                    .filter_map(|x| {
                        if let Value::Bytes(b) = x {
                            Some(b.len())
                        } else {
                            None
                        }
                    })
                    .max()
                    .unwrap_or(0),
                _ => 0,
            },
        })
    }
}
// Sorted little-endian pairs extracted from src/unicode-data.cpp.
fn lookup(table: &[u8], c: u32, range: bool) -> u32 {
    let word = |i: usize| u32::from_le_bytes([table[i], table[i + 1], table[i + 2], table[i + 3]]);
    let (mut lo, mut hi) = (0, table.len() / 8);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if word(8 * mid) <= c {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    if lo > 0 && (range || word(8 * (lo - 1)) == c) {
        word(8 * (lo - 1) + 4)
    } else {
        c
    }
}
fn flags(c: char) -> u32 {
    lookup(include_bytes!("categories.bin"), c as u32, true)
}
fn chinese(c: char) -> bool {
    matches!(c as u32,0x4e00..=0x9fff|0x3400..=0x4dbf|0x20000..=0x2a6df|0x2a700..=0x2b73f|0x2b740..=0x2b81f|0x2b920..=0x2ceaf|0xf900..=0xfaff|0x2f800..=0x2fa1f)
}
impl Vocab {
    /// Return the family selected by tokenizer.ggml.model.
    pub fn kind(&self) -> VocabType {
        self.config.kind
    }
    /// Tokenize ordinary text. The flag adds the model's boundary tokens.
    /// User-defined tokens are recognized. Control spellings remain ordinary text.
    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<usize>> {
        self.tokenize_with_special(text, add_special, false)
    }
    // mirrors: src/llama-vocab.cpp::llama_vocab::impl::tokenizer_st_partition
    /// Optionally recognize control and unknown token spellings in the input.
    /// Longer special pieces take precedence over overlapping shorter ones.
    pub fn tokenize_with_special(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if add_special {
            out.extend(self.config.bos)
        }
        let mut fragments = vec![Ok(text)];
        for &id in &self.config.specials {
            let token = &self.tokens()[id];
            if !parse_special && token.kind != 4 {
                continue;
            }
            let Ok(piece) = std::str::from_utf8(&token.text) else {
                continue;
            };
            if !text.contains(piece) {
                continue;
            }
            let mut next = Vec::new();
            for frag in fragments {
                let Ok(raw) = frag else {
                    next.push(frag);
                    continue;
                };
                for (i, part) in raw.split(piece).enumerate() {
                    if i != 0 {
                        next.push(Err(id))
                    }
                    if !part.is_empty() {
                        next.push(Ok(part))
                    }
                }
            }
            fragments = next;
        }
        for (i, fragment) in fragments.into_iter().enumerate() {
            let text = match fragment {
                Err(id) => {
                    out.push(id);
                    continue;
                }
                Ok(raw) => raw,
            };
            match self.kind() {
                VocabType::Plamo2 | VocabType::Plamo3 => self.plamo(text, &mut out),
                VocabType::Ugm => self.unigram(text, &mut out)?,
                VocabType::Rwkv => self.config.trie.tokenize(
                    text.as_bytes(),
                    self.config.unk,
                    self.tokens().len(),
                    &mut out,
                )?,
                VocabType::Test => {
                    let count = self.tokens().len() as u64;
                    if count == 0 {
                        return Err(bad("empty test vocabulary"));
                    }
                    for chunk in text.as_bytes().chunks(5) {
                        let hash = chunk.iter().fold(0u64, |h, &b| h * 31 + u64::from(b));
                        out.push((hash % count) as usize);
                    }
                }
                VocabType::Wpm => self.wordpiece(text, &mut out),
                VocabType::Spm => self.sentencepiece(text, &mut out, i == 0)?,
                VocabType::Bpe => self.bpe(text, &mut out)?,
                kind => {
                    return Err(Error::new(
                        ErrorKind::Unsupported,
                        format!("tokenizer {kind:?}"),
                    ));
                }
            }
        }
        if add_special {
            out.extend(self.config.end)
        }
        if out.iter().any(|&i| i >= self.tokens().len()) {
            return Err(bad("token id"));
        }
        Ok(out)
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_wpm_session
    fn wordpiece(&self, text: &str, out: &mut Vec<usize>) {
        let cfg = &self.config;
        let mut word = String::new();
        let finish = |s: &mut String, out: &mut Vec<usize>| {
            if s.is_empty() {
                return;
            }
            let base = out.len();
            let prefixed = format!("▁{s}");
            let mut bytes = prefixed.as_bytes();
            while !bytes.is_empty() {
                if let Some((n, id)) = (1..=bytes.len().min(cfg.max))
                    .rev()
                    .find_map(|n| self.id(&bytes[..n]).map(|id| (n, id)))
                {
                    out.push(id);
                    bytes = &bytes[n..]
                } else {
                    out.truncate(base);
                    out.push(cfg.unk);
                    break;
                }
            }
            s.clear()
        };
        for mut c in text.chars() {
            if cfg.strip {
                c = char::from_u32(lookup(include_bytes!("nfd.bin"), c as u32, false)).unwrap_or(c)
            }
            let f = flags(c);
            if f & 256 != 0 {
                finish(&mut word, out);
                continue;
            }
            if c == '\0' || c == '�' || f & 128 != 0 || (cfg.strip && f & 16 != 0) {
                continue;
            }
            let isolate = f & 32 != 0 || (c < '\u{7f}' && f & 64 != 0) || chinese(c);
            if isolate {
                finish(&mut word, out)
            }
            if cfg.lower {
                c = char::from_u32(lookup(include_bytes!("lower.bin"), c as u32, false))
                    .unwrap_or(c)
            }
            word.push(c);
            if isolate {
                finish(&mut word, out)
            }
        }
        finish(&mut word, out)
    }
}
mod merge;

mod deepseek;

mod decode;
mod nfc;
mod patterns;
mod plamo;
pub(crate) mod rwkv;
mod ugm;
