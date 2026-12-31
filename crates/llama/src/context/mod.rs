//! Synchronous, causal CPU inference over independent sequences.
mod encode;
mod memory;
mod state;
use crate::{Model, Session};
use std::{
    collections::BTreeMap,
    io::{Error, ErrorKind, Result},
};
fn invalid(s: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, s.to_owned())
}

/// Pool final normalized hidden states across the current batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pooling {
    /// Return individual embeddings only.
    #[default]
    None,
    /// Average over all rows belonging to a sequence.
    Mean,
    /// First row.
    Cls,
    /// Last row.
    Last,
    /// Encoder classification scores from the first position.
    Rank,
}
/// CPU context limits and output options.
#[derive(Clone, Copy, Debug)]
pub struct ContextParams {
    /// Maximum positions per sequence. Zero inherits the model limit.
    pub n_ctx: usize,
    /// Maximum rows per call.
    pub n_batch: usize,
    /// Maximum rows in an internal chunk.
    pub n_ubatch: usize,
    /// Exclusive upper bound on sequence IDs.
    pub n_seq_max: usize,
    /// Expose final hidden states.
    pub embeddings: bool,
    /// Sequence pooling strategy.
    pub pooling: Pooling,
    /// Use online attention normalization.
    pub flash_attn: bool,
}
impl Default for ContextParams {
    fn default() -> Self {
        Self {
            n_ctx: 0,
            n_batch: 512,
            n_ubatch: 128,
            n_seq_max: 1,
            embeddings: false,
            pooling: Pooling::None,
            flash_attn: false,
        }
    }
}
/// One model input.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// Vocabulary index.
    Token(usize),
    /// Already scaled model input.
    Embedding(Vec<f32>),
}
/// A single input with explicit routing.
#[derive(Clone, Debug)]
pub struct BatchRow {
    /// Token or input embedding.
    pub input: Input,
    /// Destination sequences.
    pub sequences: Vec<usize>,
    /// Absolute RoPE position, or append at the next position.
    pub position: Option<usize>,
    /// Retain the output for each destination.
    pub output: bool,
}
/// Extended batch of token or embedding rows.
#[derive(Default, Debug)]
pub struct BatchExt {
    /// Rows in evaluation order.
    pub rows: Vec<BatchRow>,
}
impl BatchExt {
    /// Append a token at the next available position.
    pub fn push(&mut self, token: usize, seq: usize, output: bool) {
        self.rows.push(BatchRow {
            input: Input::Token(token),
            sequences: vec![seq],
            position: None,
            output,
        })
    }
    /// Evaluate a prompt and retain the last token's output.
    pub fn prompt(ids: &[usize], seq: usize) -> Self {
        let mut b = Self::default();
        for (i, &id) in ids.iter().enumerate() {
            b.push(id, seq, i + 1 == ids.len())
        }
        b
    }
}
/// Legacy single-sequence batch.
#[deprecated(note = "use BatchExt::prompt")]
pub struct Batch<'a> {
    /// Prompt token IDs.
    pub tokens: &'a [usize],
    /// Destination sequence.
    pub sequence: usize,
}
struct Sequence<'a> {
    session: Session<'a>,
    history: Vec<(usize, Input)>,
}
impl Sequence<'_> {
    fn append(&mut self, pos: usize, input: &Input) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = match input {
            Input::Token(id) => self.session.step(Some(*id), &[], pos),
            Input::Embedding(v) => self.session.step(None, v, pos),
        }?;
        self.history.push((pos, input.clone()));
        Ok(out)
    }
}
struct Output {
    seq: usize,
    logits: Vec<f32>,
    embedding: Vec<f32>,
}
/// CPU decoder context. Output indices follow row order then sequence order.
///
/// ```
/// use vexa_llama_rs::{BatchExt,Context,Model};
/// let model=Model::load("../../tests/fixtures/tiny.gguf",Default::default())?;
/// let mut ctx=Context::new(&model,Default::default())?;
/// let mut token=1;
/// for expected in [50,96,44]{
///     ctx.process(&BatchExt::prompt(&[token],0))?;
///     token=ctx.greedy(0).unwrap();
///     assert_eq!(token,expected);
/// }
/// # Ok::<(),std::io::Error>(())
/// ```
pub struct Context<'a> {
    model: &'a Model,
    params: ContextParams,
    seq: BTreeMap<usize, Sequence<'a>>,
    out: Vec<Output>,
    pool: BTreeMap<usize, Vec<f32>>,
    abort: Option<Box<dyn Fn() -> bool + Send + Sync + 'a>>,
}
impl<'a> Context<'a> {
    /// Allocate sequence caches lazily.
    pub fn new(model: &'a Model, mut params: ContextParams) -> Result<Self> {
        let g = model
            .graph
            .as_ref()
            .ok_or_else(|| invalid("vocabulary-only model"))?;
        let limit = g.limit();
        if g.is_encoder() {
            params.embeddings = true
        } else if params.pooling == Pooling::Rank {
            return Err(invalid("rank requires encoder"));
        }
        if params.n_ctx == 0 {
            params.n_ctx = limit
        }
        if params.n_ctx > limit
            || params.n_batch == 0
            || params.n_ubatch == 0
            || params.n_seq_max == 0
            || (!params.embeddings && params.pooling != Pooling::None)
        {
            return Err(invalid("context parameters"));
        }
        Ok(Self {
            model,
            params,
            seq: BTreeMap::new(),
            out: vec![],
            pool: BTreeMap::new(),
            abort: None,
        })
    }
    /// Check for cancellation before each sequence step.
    pub fn set_abort_callback(&mut self, callback: impl Fn() -> bool + Send + Sync + 'a) {
        self.abort = Some(Box::new(callback))
    }
    /// Process an extended decoder batch. Failed calls leave caches and previous outputs intact.
    // mirrors: src/llama-context.cpp::process
    pub fn process(&mut self, batch: &BatchExt) -> Result<()> {
        if batch.rows.is_empty() || batch.rows.len() > self.params.n_batch {
            return Err(invalid("batch size"));
        }
        if self.model.graph.as_ref().is_some_and(|g| g.is_encoder()) {
            return self.encode(batch);
        }
        let mut old = BTreeMap::new();
        let mut outputs = vec![];
        let mut pools = BTreeMap::<usize, Vec<f32>>::new();
        let mut counts = BTreeMap::<usize, usize>::new();
        let result = (|| -> Result<()> {
            for chunk in batch.rows.chunks(self.params.n_ubatch) {
                for row in chunk {
                    if row.sequences.is_empty() {
                        return Err(invalid("no sequence"));
                    }
                    for (i, &id) in row.sequences.iter().enumerate() {
                        if id >= self.params.n_seq_max || row.sequences[..i].contains(&id) {
                            return Err(invalid("sequence ID"));
                        }
                        if self.abort.as_ref().is_some_and(|cb| cb()) {
                            return Err(Error::new(ErrorKind::Interrupted, "evaluation cancelled"));
                        }
                        let seq = match self.seq.entry(id) {
                            std::collections::btree_map::Entry::Vacant(e) => e.insert(Sequence {
                                session: self.model.session(self.params.flash_attn)?,
                                history: vec![],
                            }),
                            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        };
                        old.entry(id).or_insert(seq.history.len());
                        let pos = row
                            .position
                            .unwrap_or_else(|| seq.history.last().map_or(0, |(p, _)| p + 1));
                        if pos >= self.params.n_ctx || seq.history.len() >= self.params.n_ctx {
                            return Err(invalid("context full"));
                        }
                        let (logits, embedding) = seq.append(pos, &row.input)?;
                        match self.params.pooling {
                            Pooling::None | Pooling::Rank => (),
                            Pooling::Mean => {
                                let v =
                                    pools.entry(id).or_insert_with(|| vec![0.; embedding.len()]);
                                for (a, b) in v.iter_mut().zip(&embedding) {
                                    *a += b
                                }
                                *counts.entry(id).or_default() += 1
                            }
                            Pooling::Cls => {
                                pools.entry(id).or_insert_with(|| embedding.clone());
                            }
                            Pooling::Last => {
                                pools.insert(id, embedding.clone());
                            }
                        }
                        if row.output {
                            outputs.push(Output {
                                seq: id,
                                logits,
                                embedding,
                            })
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for (id, n) in old {
                if n == 0 {
                    self.seq.remove(&id);
                } else if let Some(s) = self.seq.get_mut(&id) {
                    s.session.truncate(n);
                    s.history.truncate(n)
                }
            }
            return Err(e);
        }
        for (id, count) in counts {
            if let Some(v) = pools.get_mut(&id) {
                for a in v {
                    *a /= count as f32
                }
            }
        }
        self.pool = pools;
        self.out = outputs;
        Ok(())
    }
    /// Decode an extended batch.
    pub fn decode(&mut self, b: &BatchExt) -> Result<()> {
        if self.model.graph.as_ref().is_some_and(|g| g.is_encoder()) {
            return Err(invalid("encoder-only model"));
        }
        self.process(b)
    }
    /// Convert a legacy batch to an extended prompt.
    #[deprecated(note = "use process")]
    #[allow(deprecated)]
    pub fn decode_batch(&mut self, b: Batch<'_>) -> Result<()> {
        self.process(&BatchExt::prompt(b.tokens, b.sequence))
    }
    /// Number of retained outputs.
    pub fn n_outputs(&self) -> usize {
        self.out.len()
    }
    /// Sequence for a retained output.
    pub fn output_seq(&self, i: usize) -> Option<usize> {
        Some(self.out.get(i)?.seq)
    }
    /// Vocabulary logits at a retained output.
    pub fn logits(&self, i: usize) -> Option<&[f32]> {
        let v = &self.out.get(i)?.logits;
        (!v.is_empty()).then_some(v.as_slice())
    }
    /// Highest logit, preferring earlier tokens on ties.
    pub fn greedy(&self, i: usize) -> Option<usize> {
        let v = self.logits(i)?;
        Some((1..v.len()).fold(0, |a, b| if v[b] > v[a] { b } else { a }))
    }
    /// Normalized final hidden state.
    pub fn embedding(&self, i: usize) -> Option<&[f32]> {
        if !self.params.embeddings {
            return None;
        }
        Some(&self.out.get(i)?.embedding)
    }
    /// Pooled hidden state for the latest batch.
    pub fn embedding_seq(&self, id: usize) -> Option<&[f32]> {
        self.pool.get(&id).map(Vec::as_slice)
    }
}
