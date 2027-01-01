# Vexa implementation reference

See [Publishing Vexa](RELEASING.md) for the GitHub Release workflow, tag versions and crates.io credentials.

Independent, in-progress Rust port of ggml-org/llama.cpp 1.2.0. This checkpoint covers the 50% loader, tokenizer and architecture dispatch milestone. Generation uses synthetic token IDs. Vocab::tokenize and Vocab::detokenize support selected WordPiece, SentencePiece, UGM, RWKV, PLaMo 2, PLaMo 3 and BPE vocabularies. Incremental CPU inference now runs on selected layouts. The all-architecture milestone is in progress.

## Try the tiny model

From the workspace root with Rust 1.85.0, rustfmt and Clippy installed, run the following offline checks. The dependencies are vendored.

```sh
cargo test --offline -p vexa-llama-rs --test tiny -- --nocapture
cargo test --offline -p vexa-llama-rs --test load
cargo test --offline -p vexa-ggml-cpu --test scheduler
cargo test --offline --workspace --locked
cargo test --offline --workspace --locked --release
cargo clippy --offline --workspace --all-targets --all-features -- -D warnings
```

A Rust caller can use the local llama crate with the bundled fixture.

```rust
fn main() -> std::io::Result<()> {
    let model = vexa_llama_rs::Model::load("tests/fixtures/tiny.gguf", Default::default())?;
    let ids = model.greedy(&[1], 16, true)?;
    println!("{ids:?}");
    Ok(())
}
```

Model::load recognizes 188 upstream architecture names. CPU forward tests cover small Llama, Llama 4, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5, Qwen3-Next, Gemma, Gemma 2, Gemma 3, Gemma 4, Phi-2, Phi-3, GPT-2, DeepSeek-V2, DeepSeek-V3.2, Qwen2-MoE, Grok, DBRX, Mamba, Mamba 2, Jamba, RWKV-6, RWKV-7, Deci, Falcon, GPT-NeoX and MPT models.

Additional decoder fixtures exercise Baichuan, Bloom, Refact, StarCoder, StarCoder 2, StableLM, Qwen, Qwen2-VL (text only), OLMo, OLMo 2, InternLM2, SmolLM3, MiniCPM, Granite, Mistral 3, XVERSE, Orion, CodeShell, Arcee, EXAONE, Seed-OSS, Jais 2 and Nemotron. Gemma Embedding uses bidirectional attention. These small fixtures exercise specific layouts. They do not establish numerical parity on production checkpoints.

Qwen3-VL, Qwen3-VL-MoE and the inherited Qwen3-TTS graph support text and externally computed DeepStack vectors. For a model of width D with N DeepStack layers, each `Input::Embedding` contains D base values followed by N consecutive D-value residuals in layer order. Token rows omit these additions. Positions are scalar. Audio synthesis, image preprocessing and independent temporal and spatial positions are unsupported. Qwen3.5-MoE tests cover recurrent and gated attention layers, routed experts and a gated shared expert with separate weights. Multi-token prediction heads are unsupported.

Granite MoE and Granite SWA tests use separate routed gate and up projections. The shared expert has separate projections for Granite MoE and a combined gate and up projection for Granite SWA. SWA uses per-head attention sinks and per-layer window and RoPE patterns. The window limits visible history. The session still retains earlier rows for replay. Granite Hybrid uses Mamba 2 for layers with zero KV heads. The tested hybrid layout uses dense feed-forward layers. Granite vision inputs and per-layer expert counts remain unverified.

Granite Switch expects token IDs and a fused QKV projection. Activation tokens select adapter slots and are replaced before embedding lookup. Each sequence tracks the activation count and sum of slot IDs at each prefix. The router combines these with the number of ordinary tokens to compute the rounded softmax-weighted slot. Slot zero is the base slot. The loader expects stacked A and B matrices for Q, K, V, attention output and all three feed-forward projections. Tests use two adapters with rank two. Raw embedding input is unsupported. Floating-point rounding close to slot boundaries may differ from other backends.

Arctic combines a dense branch after attention with experts operating on the original layer input. The DeepSeek v1 fixture has a dense first layer, two shared experts and two selected experts out of four on later layers. PhiMoE uses biased RMS normalization and renormalizes the selected expert weights. OLMoE normalizes full query and key projections and preserves the selected softmax mass. PLaMo, Command R and Cohere 2 reuse the normalized layer input in both parallel branches. Cohere 2 applies rotary positions on local layers. OpenELM uses a fused QKV projection and per-head RMS normalization. The small fixtures use fixed head counts. Larger Command R layouts with additional Q/K normalization and variable-width OpenELM checkpoints remain unverified.

ChatGLM and GLM4 use fused SwiGLU projections. GLM4 applies post-attention and post-FFN RMS normalization. GLM4-MoE defaults to sigmoid gating and also supports softmax. Expert selection uses the correction bias while mixing uses the original scores. ERNIE 4.5 covers dense and MoE text layouts. Tests use scalar positions, separate routed expert projections and a single leading dense layer for MoE. The tests exclude multi-token prediction and independent spatial positions.

GLM-DSA uses adjacent rotary pairs for its sparse indexer. A shared layer takes the selected positions from the preceding full indexer and reads its own latent cache. The test covers alternating full and shared layers, omitted index weights and cache truncation. DeepSeek2-OCR exercises only the language decoder. It uses full multi-head attention with NeoX rotary pairs and a frequency base of 10,000. PaddleOCR uses the ERNIE layout with scalar text positions. Image ingestion and recognition are outside these tests. MiniCPM3 expands the fused KV projection per head, rotates the query suffix and shared key suffix, and caches the resulting keys and values. The test uses different key and value widths and unscaled positions.

Nemotron-H supports the dense causal layout with separate Mamba 2, attention and squared ReLU feed-forward blocks. The fixture excludes routed experts and multi-token prediction.

LFM2, LFM2-MoE and LFM3 use causal short convolutions on layers with zero KV heads. A convolution of width K reads the current gated input and up to K−1 previous inputs, with zeros for missing history. Each convolution ring stores at most K−1 gated inputs in token order, even across position gaps or repeats. Local attention evicts by position. After eviction, truncation uses the retained token IDs or input embeddings and positions to reconstruct the prefix on the next append. LFM2-MoE supports softmax and sigmoid routing. LFM3 applies a sigmoid gate per attention head and supports paired post norms. These fixtures cover causal text decoding. Non-causal and decision models are unsupported.

Falcon-H1 keeps the attention and Mamba 2 histories separate and adds both branch outputs before the residual connection. The loader accepts the upstream unsuffixed FFN norm tensor. For Falcon-H1, Granite Hybrid and Nemotron-H variants, a missing optional convolution bias is treated as zero. Nemotron-H-MoE uses sigmoid routing on the original input, optional paired latent projections, squared ReLU experts and a shared expert. The fixture selects two of four experts in one FFN block and one of three in another. The tests cover the causal trunk only.

BailingMoE and BailingMoE2 have synthetic CPU coverage for routed and shared experts. The second version supports leading dense layers, per-head Q/K normalization and configurable sigmoid or softmax routing. EXAONE 4 covers post-normalization and the 64-layer sliding window pattern. NextN is unsupported. Real checkpoint parity remains unverified.

EXAONE MoE covers alternating local rotary and global non-rotary attention. DOTS1 covers a dense prefix followed by shared and routed experts. Hunyuan Dense and MoE apply query and key normalization after rotary positions. Tests use synthetic text inputs and constant feed-forward widths. Hunyuan VL remains separate.

SmallThinker tests exercise gated ReLU experts and dense-first sliding attention with short sequences. BitNet tests cover the F32 graph and both intermediate RMS normalizations. Apertus accepts scalar or per-layer xIELU coefficients. These tests do not establish numerical parity with production checkpoints.

Kimi Linear and BailingMoE3 test alternating recurrent KDA and compressed MLA layers on synthetic F32 text models. Each KDA layer retains its latest matrix and recent convolution inputs. MLA history grows with the prefix. Tests cover separate Q/K/V convolution weights and split MLA key/value projections. Production checkpoints, multi-axis positions and NextN remain unverified.

RWKV6Qwen2 uses grouped keys and values with gated linear attention. ARWKV7 supports five or six time-mix streams depending on whether both output gate projections are present. Both use a single shifted input plus the latest recurrent matrix per layer. Tests exercise F32 synthetic models and cache replay. Numerical parity with production weights remains unverified.

OpenAI MoE tests cover alternating attention windows, attention sinks, projection biases and clipped SwiGLU with top-k routing. MiniMax M2 tests cover partial rotary positions and normalization across projected channels. Both use synthetic F32 weights.

AFMoE tests cover channel gating, dual RMS normalization and interleaved local attention. MiniMax M3 tests cover dense attention and single-stream sparse attention with per-group position block selection. Sparse decoding retains the full cache and filters rows on the CPU. Production checkpoint parity and batched sparse kernels remain unverified.

Step 3.5 and MiMo 2 tests alternate local and global attention plus dense and routed FFNs. Step 3.5 covers per-head gates and reduced global rotary dimensions. MiMo 2 covers unequal key and value widths and output scaling. Tests use synthetic F32 weights. NextN heads and production checkpoint comparisons remain open.

Laguna supports per-head and per-channel softplus gates, shared experts and full-first sliding attention. Mellum supports normalized softmax or sigmoid routing and local-first attention. Both apply optional YaRN scaling to global layers only. Short F32 tests verify this distinction. Long-context numerical accuracy remains unverified.

Cohere2MoE supports parallel attention and FFN branches with split or fused routed experts. NextN is unsupported. MiniCPM5 MoE uses channel gates before the attention output projection and a selection bias for routed experts. Tests use synthetic F32 weights. Real checkpoint parity remains open.

Dream, LLaDA, LLaDA-MoE and RND1 support [bidirectional scoring and iterative generation](#diffusion-generation).

Moshi accepts token IDs or precomputed frame embeddings at model width. All layers use the same positive sliding window. If the output head is shorter than the input vocabulary, the remaining scores are negative infinity. Those IDs remain valid inputs. Each layer keeps a ring of K/V rows within the active position window. Equal positions can occupy multiple rows. Raw audio processing and audio code generation remain unavailable.

PLaMo 3 uses fused QKV and SwiGLU projections, per-head query and key normalization and separate post-attention and post-FFN RMS gains. Key and value widths can differ. With a positive sliding window the default pattern uses full attention every eighth layer. A scalar period or a layer mask can override this pattern. Without a sliding window every layer uses full attention.

CogVLM routes token IDs to language projections and Input::Embedding rows to visual projections. Supply projected vectors at model width through Context::process. Both paths use the same KV history and unscaled RoPE with base 10000. This subset requires equal query and KV head counts. Raw image processing and the vision projector remain unavailable.

Hunyuan-VL supports text tokens only. The decoder applies NTK frequency scaling and normalizes queries and keys after rotary encoding. Text uses positions [p, p, p, 0], leaving the fourth rotary section unchanged. Image inputs and independent spatial positions remain unsupported. Hunyuan Dense and Hunyuan-VL treat a single expert as a dense feed-forward layer.

Spark 2.5 applies a sigmoid gate to each attention head before the output projection. Both local and global layers use rotary encoding. The local frequency base can differ. The CPU path uses an approximation of the error function for GeGLU. Tests alternate between two and three query heads.

Mistral 4 shares the DeepSeek 2 latent attention decoder. Tests cover split key and value projections, unscaled rotary encoding and cache replay. Mistral Large 4 remains separate.

Ergo uses squared ReLU in dense layers and both expert branches. Each selected expert has its own RMS gain before mixing. The shared expert has a separate normalization step. Learned channel gains scale the attention and feed-forward residuals. The default schedule uses three local rotary layers followed by one global layer without rotation. The tested subset uses full rotary head width.

Maion Coder interleaves dense SwiGLU blocks with latent experts. The router uses the full normalized input and selects a per-layer number of experts. Experts operate on the down-projected input and their weighted sum is projected back to model width. Sliding layers apply full-head rotary encoding. Global layers retain query and key normalization without rotation.

Domyn Edge uses independent window and rotary masks. Local layers can use narrower heads and partial rotary encoding with the global frequency base. Each layer scales attention by its own head width. Queries use unweighted RMS normalization and keys use learned gains. The tested subset requires equal key and value widths within each layer and a positive even local rotary dimension.

Bienenelfe-1 and Kolibri-1 share a decoder. Local layers use rotary encoding and global layers use unrotated queries and keys. The router adds bias only when selecting experts. It computes softmax or sigmoid weights from the original logits, optionally normalizes the selected weights and adds one shared expert. The tested subset uses full rotary head width.

Maple uses the sliding-window mask to enable rotary encoding on local layers. Global layers retain query and key RMS normalization. Experts clamp the gate before SiLU and bound the up projection symmetrically. The tested subset uses full rotary head width and synthetic GGUF weights.

PLM projects queries directly and expands a normalized KV latent into per-head keys and values. Adjacent pairs rotate only in the query and key suffix. The CPU path caches expanded states, uses squared ReLU and ties the output to token embeddings. Tests cover synthetic GGUFs with unequal key and value widths. Real checkpoint parity remains unverified.

Talkie uses parameter-free RMS normalization, per-head query gains after rotary encoding and a learned scalar per layer for the normalized input skip connection. Chameleon supports text decoding, optional query and key normalization biases and both values of `swin_norm`. It suppresses image token IDs 4 through 8195 for text output. Image generation remains unsupported. Both paths have synthetic CPU tests.

MainCoder applies per-head RMS normalization after adjacent-pair rotary encoding and requires full rotary width. Nanbeige reuses physical weights across `num_loops` passes with a separate KV cache for each logical layer. By default it applies the output normalization between passes. Set `skip_loop_final_norm` to true in GGUF to omit those intermediate normalizations. The last output still receives normalization. The logical depth limit is 512 layers.
Jais uses biased LayerNorm, fused QKV, optional ALiBi and gated SiLU with inverse head-width attention scaling. The openPangu-Embedded decoder uses rotary attention with a required attention output bias and supports tied embeddings. Llama Embed uses `Context::encode` for dense bidirectional sequences. Its MoE and causal configurations are unsupported. These paths have synthetic CPU tests only.

Clover MoE combines full gated attention with recurrent delta layers. The CPU path accepts an explicit recurrent mask or a positive full-attention interval. Both layer types must be present. Tests exercise shared and routed-only experts, cache replay and invalid dimensions.

Flint supports independent per-layer sliding attention and rotary masks, attention sinks, Q/K RMS normalization, dense leading layers and routed plus shared experts. Tests use synthetic F32 tensors and binary masks. Real checkpoint parity remains open.

For vLLM Decision2, call `model.decision_scores(&ids, 4, &[1, 3], false)?` on a single sequence of at least five tokens. Here the question ends at index 4 and the two answers end at indices 1 and 3. Indices are zero-based and inclusive. The return value contains raw scores in option order. Empty, duplicate or out-of-range option ends and overlaps with the question endpoint return errors. Token generation and batched span pooling are unsupported for this architecture.

Run `python3 xtask/audit.py ../llama.cpp-1.2.0` to compare MAP.md with a fresh inventory and cross-check builder names against the forward fixture lists. The audit checks registration. Run the tests separately to execute the models.

ModelParams::vocab_only allows inspection of token arrays without a graph. The BERT fixture exercises exact byte lookup and lossless saving. The loader retains the input bytes and materializes supported weights in F32. TinyModel recomputes each prefix. The incremental decoder supports grouped-query attention. Select online softmax with the flash flag.

```rust
let mut session = model.session(true)?;
let logits = session.extend(&[1, 50, 96])?;
session.truncate(2);
let alternate = session.decode(44)?;
```

Use `Session::decode_at(token, position)` for explicit zero-based positions. Positions may repeat or skip forward. The next `decode(token)` advances from the last position. Both the token count and positions are subject to the model context limit.

Llama 4 local layers retain the current aligned block of 8,192 positions. When a token at position 8,192 follows position 8,191, each local layer starts a fresh block after the token succeeds. Global layers keep both tokens. Setting `attention.sliding_window` to zero disables chunking. Repeated positions can increase the number of rows per block.

`Session::len()` counts the logical prefix. `Session::cached_rows()` reports resident rows in the first layer. Use `Session::cached_rows_for_layer(i)` for a zero-based layer index. It returns `None` outside the model. Ordinary causal attention layers with a positive resolved window evict local K/V rows by position. The runtime selects a ring from the layer configuration. Sparse indexing, latent attention and recurrent kernels use their own history layouts. With one token per position each local layer retains at most its window size. Repeated positions may retain more rows. Global layers retain the full prefix. Input IDs, projected embeddings and positions remain in memory for rewind. After truncation of an evicted prefix the cache is empty until the next append replays the retained inputs. Replay time grows with prefix length.

Attention sinks contribute learned scores to softmax normalization without occupying KV rows. In a four-layer expert decoder with two global layers and two local layers of width two, 23 consecutive tokens occupy 50 KV rows (46 global and four local).

Gemma 4 can share local and global KV history between layers. `Session::cache_owner(i)` identifies the supplying layer. `cached_rows_for_layer(i)` reports the rows visible to the reader. Use `total_cached_rows()` to count physical rows across all cache buffers once. For example, with a two-position window, one local owner, one global owner and two readers, 16 consecutive tokens occupy 18 rows. Row counts exclude replay inputs and do not measure allocated bytes.

Each session owns its history. A failed prompt append restores the prefix. RWKV layers keep one state row. Mamba, gated delta and KDA buffers keep the latest matrix and up to K−1 raw convolution inputs for a kernel of width K. Falcon-H1 keeps the SSM buffers separate from global attention. A recurrent session reconstructs a truncated prefix on the next append using retained input IDs or embeddings and positions. Rewind time grows with prefix length. Global attention still retains full K/V history. Inline paired LoRA factors on 2D projections have unit scale. External adapter files, scaled RoPE outside the Laguna and Mellum YaRN paths, multimodal positions, multi-token prediction and general production checkpoint parity remain unverified or unsupported. The independent golden logits cover the tiny Llama case. The other forward tests check generated F32 inputs, shapes, cache behavior and online softmax agreement.

The CPU scheduler reuses workers for matrix products. Scheduler::mul_mat expands encoded weights once per call, then computes scalar row products. The tests compare serial and threaded results for 37 storage types and check F32 and Q8_0 greedy generation against 16 reference tokens.

The gguf crate borrows tensor payloads from input bytes. Its snapshot helper copies a file into a read-only anonymous mapping. The writer emits canonical padding for tensor files. The vocabulary fixtures are copied from models/ in the supplied release, copyright the ggml authors, under the included MIT license.

The ggml and ggml-cpu crates run a scalar F32 graph. See crates/ggml-cpu/tests/layer.rs for the single-head test. It checks finite output on synthetic weights. Numerical parity against a complete upstream model remains unverified.

## Scalar quantization

The ggml-cpu quant module exposes decode_row and dot_row for all 37 storage types. The dot path expands a row and multiplies by F32 input. It allocates a temporary buffer. Four specialized block products pair Q4_0 and Q5_0 with Q8_0 and Q4_1 and Q5_1 with Q8_1.

encode_row and vec_dot cover all 37 storage types. IQ1_S, IQ2_XS and IQ2_XXS default to unit importance. encode_iq accepts custom importance weights for IQ1 through IQ3. Most vec_dot pairs use scalar F32 expansion. The tests exercise 750 packed reference blocks and 95,456 decoded reference values. Quantization kernels expect little-endian byte slices. The CPU loader converts big-endian fields for 28 storage types and rejects the remaining nine in big-endian files. See tests/fixtures/README.md for the reference data format.

```sh
cargo test --offline --release -p vexa-ggml-cpu --test blocks
```

See STATUS.md for the next function and MAP.md for coverage. To generate a fresh inventory without losing recorded progress, run

```sh
cargo run --offline -p vexa-xtask -- ../llama.cpp-1.2.0 > MAP.new
```

The original source tree is separate from this code archive. Only inventory regeneration needs that tree.

## Checking a model before graph construction

Run `cargo run --offline --locked -p vexa-llama-rs --example inspect_gguf` from the workspace root. Append `-- path/to/model.gguf` to inspect another file.

Open a file with `ModelParams { vocab_only: true, ..Default::default() }`. This keeps the original GGUF bytes and bypasses graph construction. Use the following methods on the returned model.

- `model.hparams()?` returns the typed GGUF fields in the architecture namespace, including unrecognized keys. `model.gguf()?` exposes every namespace. `model.save(writer)?` preserves the original file.
- `model.arch().layout()` exposes direct metadata and tensor declarations from the supplied source. The key prefix `%s` stands for the GGUF architecture name. Tensor placeholders `{i}` and `{expert}` denote indices.
- `model.validate_layout()?` checks common fields, expert routing limits, architecture-specific declarations and required weights. The 15 dense and eight BERT-family validators check dimensions. Other architectures use static checks. Conditional weights, alternate representations and dimensions for those architectures still need verification alongside their graphs. Passing this check does not imply that a production checkpoint can run.
- `model.arch().check_graph()` resolves the same builder as normal loading. 142 architectures have a CPU builder. The remaining 46 recognized variants return `Error::Arch` with the missing graph name. The file loader wraps this in `std::io::Error` for compatibility. `Arch::UNKNOWN` is separate from the 188 names.

The catalog has model-specific declarations for 186 architectures. CLIP is a quantization-only placeholder in the upstream model factory. GPTJ has an enum name and no factory entry in this release. Neither supplies a tensor layout here. KOLIBRI1 shares BIENENELFE1's loader in the supplied release.

The Rust tables are checked in. To regenerate from the original source, run `python3 xtask/schema.py ../llama.cpp-1.2.0` from the workspace root. The script reads direct declarations and follows inherited loader methods. It generates both the catalog and the milestone-50 dispatch file. Update the generator when adding builders. No Python or C++ is required to build or test the crate.

Run `cargo test --locked --offline -p vexa-llama-rs --test dispatch --test encoders --test load` for the loader gate. Tests include all named architectures, invalid metadata, a synthetic Mamba layout, eight synthetic BERT variants, and the tiny Llama file.

## Checking dense weights

Load with `ModelParams { vocab_only: true, ..Default::default() }` and call `model.validate_dense()?` to check required weights without constructing an execution graph. Use `model.dense_layers()?` for the validated list of blocks. Each entry reports the query and KV head counts, feed-forward width, local window size and rotary frequency base. A missing window means full attention. A missing rotary base means the block omits RoPE.

The validator covers 15 dense layouts, including Llama, GPT-2, Qwen2, Qwen3, Gemma, Gemma 2, Gemma 3, Gemma Embedding, OLMo, OLMo 2, InternLM2, SmolLM3, Granite, MiniCPM and Mistral 3. OLMo 2 and InternLM2 require a separate output projection. Gemma Embedding requires a sliding window. Validation checks selected optional tensors and metadata. It does not establish inference support. Mixture-of-experts layouts remain unsupported.

Run `cargo test --offline -p vexa-llama-rs --test layouts` to check synthetic grouped-query models, including periodic and explicit local attention patterns, missing weights and malformed fields. The new layouts have not been verified against production checkpoints.

GPT-2 validation requires learned position embeddings, packed QKV and layer biases. The Llama checks cover rotary dimensions, frequency base and optional frequency or LongRoPE factor shapes.

RWKV uses greedy longest-prefix matching on unescaped bytes. An unmatched byte needs a configured unknown token because this API uses unsigned token IDs. The synthetic TEST tokenizer hashes five-byte chunks and renders IDs in hexadecimal. Both are tested with small constructed vocabularies.

The T5 unigram tokenizer applies optional NFC and the GGUF precompiled character map before choosing the highest-scoring path. Run `cargo test --offline -p vexa-llama-rs --test ugm` for normalization, decoding, segmentation and invalid map tests. The Nomic fixture exercises vocabulary loading only. Synthetic encoder tests exercise Nomic BERT separately.

Use `cargo test --offline -p vexa-llama-rs --test plamo` to check PLaMo 2 and 3 against reference outputs for a synthetic vocabulary. The Rust implementation uses the shared prefix trie and a backward score pass. PLaMo 3 also splits runs, delimited markers and the private-use boundary character.

Use `cargo test --offline -p vexa-llama-rs --lib pre_splits -- --nocapture` to see per-type exclusions for all 47 BPE pre-tokenizer types listed by the supplied fixtures. These checks cover Unicode split lengths before vocabulary merges. The 25 output files cover 3,864 inputs each, with some outputs shared by multiple types. The test compares 177,993 splits and excludes 3,615 upstream known mismatches. Profiles outside this fixture set remain unverified.

## CPU context examples

Run from the Rust workspace root. Each example accepts a GGUF path as its first argument. With no arguments the examples use the bundled fixture and numeric token IDs.

```sh
cargo run --offline -p vexa-llama-rs --example simple_generate
cargo run --offline -p vexa-llama-rs --example chat
cargo run --offline -p vexa-llama-rs --example embeddings
cargo run --offline -p vexa-llama-rs --example batched
cargo test --offline -p vexa-llama-rs --test context
```

For a compatible text model, pass a prompt after the model path, or two strings for embeddings. The chat example uses one fixed role template and a local deterministic top-k, top-p and temperature sampler. It does not interpret model-specific Jinja templates.

Context processes causal rows synchronously. Each output is associated with a sequence ID. Mean, first and last pooling operate on the current batch, including rows whose logits were discarded. A failed batch rolls back all touched sequences. Input vectors must already be scaled. Gemma 4 per-layer token tables require token IDs.

Sequence editing replays the retained inputs. Copying a range replaces the destination history. Positions must stay nondecreasing. These choices can differ from directly editing native KV cells. Rust snapshots use GGSN v11 or GGSQ v4 followed by an RSR1 marker and a model fingerprint. They store sequence inputs and positions. The cache is reconstructed on load and previous output buffers are cleared. Use these files only with this Rust implementation. They are incompatible with native llama.cpp snapshots.

Recurrent paths retain inputs for replay. Sparse attention retains its indexing history. The CPU implementation uses F32 internally. DeepSeek support currently requires split latent projections, unscaled RoPE and ungrouped expert routing. The forward tests exercise small generated networks and do not establish parity for arbitrary checkpoints.

### Encoders and reranking

For BERT, Jina BERT v2 and v3, Nomic BERT and its MoE variant, ModernBERT, NeoBERT and EuroBERT, use `Context::encode` or `Context::process` with a complete batch. Each sequence attends bidirectionally within its own rows. The context exposes selected embeddings and returns no decoder logits. Set `Pooling::Rank` for scores from a first-position classifier. The tested variants use a single linear classifier. Model-specific classifier activations, decision layers and local-attention patterns still need reference comparisons.

Run `cargo test --offline -p vexa-llama-rs --test encoders --test layouts --test context` to check encoder isolation, four-layer decoders and the public API.

## Diffusion generation

RND1 uses bidirectional attention and normalizes selected expert weights after top-k selection. When the output projection is absent, it reuses the token embedding matrix. The default expert width is the feed-forward width divided by the number of active experts.

`Model::diffusion_logits` returns unshifted vocabulary scores for each position in a nonempty sequence. `Model::diffusion_generate` appends masks to a prompt and returns the generated suffix. It recomputes bidirectional hidden states each round and projects only the pending positions in the active block.

```rust
use vexa_llama_rs::{DiffusionSchedule, Model};

fn complete(model: &Model, prompt: &[usize], mask: usize) -> std::io::Result<Vec<usize>> {
    model.diffusion_generate(prompt, mask, 16, 8, DiffusionSchedule::Blocks(4), 0.0)
}
```

- `Blocks(4)` resolves four tokens at a time from left to right. In this example each block gets two rounds. The block size must divide the output length and the block count must divide the step count.
- `Timesteps(0.001)` considers the entire suffix at once. The endpoint must be finite and in `[0, 1)`. The final round fills all remaining masks.
- Choose one to as many steps as output tokens. The combined length must fit the context. The mask ID must be in the vocabulary and absent from the prompt.
- Guidance zero uses one forward pass. Positive guidance adds a second pass with the prompt masked. A scale of one doubles the difference between conditional and unconditional logits before adding it back to the unconditional logits.
- Each position proposes its highest-scoring non-mask token. Positions with the highest softmax confidence are filled first. Ties favor earlier positions and lower token IDs.
- The GGUF boolean `diffusion.shift_logits` selects previous-row predictions. When absent, Dream and RND1 use the preceding row and the LLaDA variants use the current row. Row zero always uses itself.

This CPU implementation requires full rotary dimensions and equal embedding and total query widths. Stochastic sampling, automatic EOS stopping and output adapters remain unsupported. Synthetic tests cover scheduling and indexing. Production checkpoint parity remains unverified.
