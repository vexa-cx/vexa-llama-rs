//! GGUF model loading and vocabulary inspection.
use crate::{Arch, runtime::CpuGraph};
use gguf::{Value, keys::*};
use std::{
    collections::HashMap,
    io::{self, Read, Result, Write},
    path::Path,
};
fn invalid(key: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("missing or invalid {key}"),
    )
}
/// Options corresponding to a subset of llama_model_params.
pub struct ModelParams {
    /// Skip graph construction and load token tables only.
    pub vocab_only: bool,
    /// CPU execution thread count.
    pub n_threads: usize,
}
impl Default for ModelParams {
    fn default() -> Self {
        Self {
            vocab_only: false,
            n_threads: 1,
        }
    }
}
/// Vocabulary entry following llama_vocab::token_data.
pub struct Token {
    /// Raw vocabulary bytes, which may contain incomplete UTF-8.
    pub text: Vec<u8>,
    /// Stored token score or zero.
    pub score: f32,
    /// llama_token_type code, defaulting to NORMAL.
    pub kind: i32,
}
/// GGUF token table with exact byte lookup and tokenizer configuration.
pub struct Vocab {
    pub(crate) config: crate::tokenizer::Config,
    tokens: Vec<Token>,
    ids: HashMap<Vec<u8>, usize>,
}
impl Vocab {
    // mirrors: src/llama-vocab.cpp::llama_vocab::impl::load
    fn load(file: &gguf::Model<'_>) -> Result<Self> {
        let value = |key: &str| file.metadata.iter().find(|e| e.0 == key).map(|e| &e.1);
        let mut config = crate::tokenizer::Config::load(file)?;
        if config.kind == crate::VocabType::None {
            return Ok(Self {
                config,
                tokens: vec![],
                ids: HashMap::new(),
            });
        }
        let Some(Value::Array(8, words)) = value(TOKENIZER_LIST) else {
            return Err(invalid(TOKENIZER_LIST));
        };
        let scores = match value(TOKENIZER_SCORES) {
            Some(Value::Array(5 | 6, v)) if v.len() >= words.len() => Some(v),
            None => None,
            _ => return Err(invalid(TOKENIZER_SCORES)),
        };
        let kinds = match value(TOKENIZER_TOKEN_TYPE) {
            Some(Value::Array(5, v)) if v.len() >= words.len() => Some(v),
            None => None,
            _ => return Err(invalid(TOKENIZER_TOKEN_TYPE)),
        };
        let mut tokens = Vec::new();
        let mut ids = HashMap::new();
        for (i, word) in words.iter().enumerate() {
            let Value::Bytes(bytes) = word else {
                return Err(invalid(TOKENIZER_LIST));
            };
            let text = if bytes.is_empty() {
                format!("[EMPTY_{i}]").into_bytes()
            } else {
                bytes.to_vec()
            };
            let score = match scores.map(|v| &v[i]) {
                Some(Value::I32(n)) => *n as f32,
                Some(Value::F32(f)) => *f,
                _ => 0.,
            };
            let kind = match kinds.map(|v| &v[i]) {
                Some(Value::I32(v)) if (0..=6).contains(v) => *v,
                None => 1,
                _ => 0,
            };
            if ids.insert(text.clone(), i).is_some() {
                return Err(invalid("duplicate token"));
            }
            if matches!(kind, 2..=4) {
                config.specials.push(i)
            }
            if config.kind == crate::VocabType::Rwkv {
                config
                    .trie
                    .insert(&crate::tokenizer::rwkv::unescape(&text)?, i)?;
            }
            if config.kind == crate::VocabType::Ugm && matches!(kind, 1 | 4 | 5) {
                config.trie.insert(&text, i)?;
                if kind == 1 {
                    config.min_score = config.min_score.min(score);
                }
            }
            tokens.push(Token { text, score, kind })
        }
        if matches!(
            config.kind,
            crate::VocabType::Plamo2 | crate::VocabType::Plamo3
        ) {
            config.init_plamo(&tokens)?;
        }
        config
            .specials
            .sort_by_key(|&id| std::cmp::Reverse(tokens[id].text.len()));
        Ok(Self {
            config,
            tokens,
            ids,
        })
    }
    /// Return tokens in GGUF ID order.
    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }
    /// Find an exact token piece without normalization.
    pub fn id(&self, bytes: &[u8]) -> Option<usize> {
        self.ids.get(bytes).copied()
    }
}
/// A GGUF file and its vocabulary with optional CPU decoder.
/// ```
/// let model=vexa_llama_rs::Model::load("../../tests/fixtures/tiny.gguf", Default::default())?;
/// assert_eq!(model.greedy(&[1],3,false)?,[50,96,44]);
/// # Ok::<(),std::io::Error>(())
/// ```
pub struct Model {
    data: Vec<u8>,
    arch: Arch,
    vocab: Vocab,
    pub(crate) graph: Option<CpuGraph>,
}
impl Model {
    pub(crate) fn replay_id(&self) -> u64 {
        self.data.iter().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        })
    }
    /// Load a GGUF from disk, mirroring llama_model_load_from_file.
    /// ```
    /// let m=vexa_llama_rs::Model::load("../../tests/fixtures/tiny.gguf",Default::default())?;
    /// assert_eq!(m.arch(),vexa_llama_rs::Arch::LLAMA);
    /// # Ok::<(),std::io::Error>(())
    /// ```
    pub fn load(path: impl AsRef<Path>, params: ModelParams) -> Result<Self> {
        Self::load_from_reader(std::fs::File::open(path)?, params)
    }
    /// Read a complete GGUF and validate its architecture and token arrays.
    pub fn load_from_reader(mut reader: impl Read, params: ModelParams) -> Result<Self> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data)?;
        let file = gguf::Model::parse(&data)?;
        let Some((_, Value::Bytes(name))) =
            file.metadata.iter().find(|v| v.0 == GENERAL_ARCHITECTURE)
        else {
            return Err(invalid(GENERAL_ARCHITECTURE));
        };
        let arch: Arch = std::str::from_utf8(name)
            .map_err(|_| invalid(GENERAL_ARCHITECTURE))?
            .parse()?;
        let vocab = Vocab::load(&file)?;
        let graph = if params.vocab_only {
            None
        } else {
            if !arch.layout().tensor_patterns().is_empty() {
                layout::validate(&file, arch, vocab.tokens.len())?;
            }
            let builder = crate::dispatch::builder(arch)
                .map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
            Some(builder(&file, arch, vocab.tokens.len(), params.n_threads)?)
        };
        Ok(Self {
            data,
            arch,
            vocab,
            graph,
        })
    }
    /// Write the original GGUF, preserving unknown keys and padding.
    pub fn save(&self, mut writer: impl Write) -> Result<()> {
        writer.write_all(&self.data)
    }
    /// Read the model architecture from general.architecture.
    pub fn arch(&self) -> Arch {
        self.arch
    }
    /// Inspect the vocabulary in llama_model_get_vocab order.
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
    /// Parse a borrowing view of all model metadata and tensors.
    pub fn gguf(&self) -> Result<gguf::Model<'_>> {
        gguf::Model::parse(&self.data)
    }
    /// Start an independent sequence with empty KV state.
    pub fn session(&self, flash: bool) -> Result<crate::Session<'_>> {
        Ok(self
            .graph
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "vocabulary-only model"))?
            .session(flash))
    }
    /// Return next-token logits after a nonempty prompt.
    pub fn logits(&self, ids: &[usize], flash: bool) -> Result<Vec<f32>> {
        self.session(flash)?.extend(ids)
    }
    /// Greedily decode token IDs on a loaded execution graph.
    pub fn greedy(&self, prompt: &[usize], steps: usize, flash: bool) -> Result<Vec<usize>> {
        self.graph
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "vocabulary-only model"))?
            .greedy(prompt, steps, flash)
    }
}

pub(crate) mod bert;
mod layout;
pub use layout::Layout;
pub(crate) mod dense;
pub use dense::DenseLayer;
impl Model {
    /// Check required dense tensor shapes without
    /// building a graph. Load with vocab_only to inspect larger layouts.
    pub fn validate_dense(&self) -> Result<()> {
        self.dense_layers().map(drop)
    }
    /// Validate dense weights and inspect each block without running inference.
    /// Returns Unsupported for unimplemented architectures and expert models.
    pub fn dense_layers(&self) -> Result<Vec<DenseLayer>> {
        dense::validate(&self.gguf()?, self.arch, self.vocab.tokens.len())
    }
}
