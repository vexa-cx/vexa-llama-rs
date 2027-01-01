# STATUS
percent: 50
milestone: 50-graphs-kv
state: in-progress
next: Remaining src/models graphs, including Clef and specialized cache paths
version: 0.0.0 — only change on explicit owner request "bump <version>"
failing_tests: none
blocked: none
updated: 2027-01-01

## milestone log
- [x] 10 foundation + gguf
- [x] 20 tensor + graph + f32 cpu ops
- [x] 30 all quant formats
- [x] 40 cpu gemm + sched + tiny e2e
- [x] 50 loader + vocab
- [50%] GGUF-Loader, Tokenizer und Architekturzuordnung für 188 Modellnamen geprüft. tests 88/88. next: Inferenzgraphen und KV-Cache.
- [ ] 60 all arch graphs + kv
- [ ] 70 public context API + examples for generate/chat/embed
- [ ] 80 sampler grammar jinja speculative lora
- [ ] 90 mtmd + non-AR + tts + quantize/perplexity APIs
- [ ] 100 cuda/metal/vulkan on-device + docs + clippy + parity

## Historical notes through milestone 50
- Source ../llama.cpp-1.2.0. Scalar encode/decode and paired dot API cover 37 types. Most dot kernels expand to F32.
- Scheduler, 16-token greedy run, independent golden logits and single-head causal flash tests pass. Q8_0 matches F32 tokens.
- Model::load executes the tiny layout only. Arch recognizes 188 names. BERT vocabulary lookup and GGUF save pass.
- WPM, SPM and BPE pass 694 input/output comparisons across 15 upstream vocabularies. Byte decoding and special-token tests pass for selected examples.
- Model::validate_dense covers 15 dense layouts. GPT-2 and Qwen tests use adapted tiny weights. Only the tiny Llama graph executes.
- Added bias and RoPE checks, RWKV byte trie and TEST chunk tokenizer. RWKV returns an error on unmatched bytes without a configured unknown ID.
- UGM supports XCDA normalization, NFC and Viterbi segmentation. Nomic checks cover normalization and decoding. Synthetic tests cover optimal paths and malformed maps. No independent upstream Nomic token sequences supplied.
- PLaMo 2 and 3 pass 280 comparisons against the extracted reference encoder on a synthetic vocabulary. All 256 byte tokens are required.
- pre_splits covers all 47 pre-types listed by the 25 reference files. 177,993 comparisons passed. 3,615 known mismatches excluded per test-unicode.cpp.
- Added BPE integration tests for digit grouping, profile defaults and Raon NFC.
- Added Gemma, Gemma 2, Gemma 3, Gemma Embedding, OLMo, OLMo 2, InternLM2, SmolLM3, Granite, MiniCPM and Mistral 3 validation on synthetic GGUFs. Model::dense_layers reports attention windows and RoPE bases. No new execution graphs.
- All eight BERT family layout tests pass on synthetic GGUFs. Static declarations cover 186 architectures. CLIP and GPTJ have no executable model layout in the upstream factory. Conditional tensors and additional shapes need architecture-level tests in milestone 60.
- Every recognized architecture has an explicit graph dispatch arm. 187 return Error::Arch with graph not ported. Only the tiny Llama layout can execute. Update xtask/schema.py alongside dispatch.rs when porting graphs.
- 88/88 workspace tests in debug and release, including 8 doctests. Clippy, formatting and the inspect_gguf example pass. Use --test-threads=2 for the larger tokenizer fixtures.
- Next generalize the Llama graph and add KV caching, then follow the architecture order in section 7.3.

## Incremental inference after milestone 50

- 107 CPU decoders with four-layer generated F32 fixtures in grouped_query_forward. Llama and Qwen2 use grouped KV heads, Qwen3 adds Q/K normalization, Qwen3-MoE routes to two of four experts, Llama 4 alternates dense and shared/routed layers, Qwen3.5 combines recurrent delta layers with gated full attention. Qwen3-Next uses grouped beta and alpha parameters, repeated query and key heads, and a gated shared expert. Its legacy ssm_in and fused expert weights are unsupported.
- Model::session supports token append, transactional prompt append and truncation. Full retained history is expensive. No bounded cache eviction or device backend yet.
- incremental_reference checks all 2,048 tiny Llama logits in both attention modes against the independent reference within 1e-4. adapter_matches_merged_projection checks an inline rank-one output adapter. Other architectures still need independent parity vectors and production GGUF validation.
- Gemma, Gemma 2 and Gemma 3 use embedding scaling and gated GELU. gemma_local_mask tests one-layer locality for Gemma 2 and 3. grouped_query_forward checks bounded final logits on both.
- 46 dispatch entries still return graph not ported. Milestone 60 remains open. See README for supported subsets.

- Gemma 4 covers per-layer inputs, shared KV and separate expert projections. Phi-2 and GPT-2 use LayerNorm and GELU. Phi-3 uses combined SwiGLU. DeepSeek-V2 and V3.2 use compressed latent attention. The V3.2 fixture selects two history entries with sparse indexing. These paths cover unscaled text models with separate projection tensors.
- Added Qwen2-MoE, Grok and DBRX, plus Mamba and Mamba 2 selective scans and Jamba mixed attention and state-space layers. The synthetic Jamba test uses dense FFNs.
- Context, BatchExt, legacy Batch conversion, token and embedding rows, pooling, position edits, replay snapshots and cancellation are wired to the CPU decoder. Examples simple_generate, chat, embeddings and batched run on the bundled fixture. Model and Context doctests generate tokens.
- Milestone 70 remains open. Missing features include native state interchange, per-context thread pools and cache types, advanced output access. The Rust snapshot format is documented in README.md.

- RWKV-6 and RWKV-7 use two previous-token shifts per layer and separate recurrent update equations. Four-layer F32 tests cover both.
- Eight non-causal encoders pass encoder_layouts with generated F32 inputs, bidirectional attention, sequence isolation and a direct classifier head. Context::process selects encode or decode from the loaded architecture. Pooling::Rank selects the first position and applies the encoder classifier.
- 142 of 188 architecture names have tested CPU paths. This count includes limited configuration subsets. No milestone credit beyond 50 until the entire graph and cache gate passes.
- Deci, Falcon, GPT-NeoX and MPT now run on four-layer fixtures. Falcon uses the original normalized residual as the FFN input. GPT-NeoX supports parallel and sequential residual paths. MPT applies per-head ALiBi slopes.
- state_files_and_wrong_model exercises full-context and per-sequence files, continuation after restore, type rejection and model fingerprint mismatch.
- The inventory audit compares 2,342 source paths and matches all 142 CPU builders with 127 decoders, ten encoders, one scoring head and four diffusion models. Run python3 xtask/audit.py ../llama.cpp-1.2.0 to reproduce it.
- Rechecked the public loader for F32 and Q8_0 in both byte orders. The CPU loader converts 28 big-endian formats. The other nine return an error. Fixed the StarCoder 2 tensor name parser.
- Added 23 decoder paths listed in README.md and Gemma Embedding. Qwen2-VL covers text only. Gemma Embedding checks that changing a later token changes an earlier embedding. No full-size checkpoint comparison was performed.
- 101 tests passed in each of dev and release with two test threads. Formatting, strict all-target all-feature Clippy and all four context examples passed.
- Qwen3-VL and Qwen3-VL-MoE accept externally supplied DeepStack rows. deepstack_rows tests input size, layer selection and state replay. Qwen3.5-MoE combines recurrent layers and gated attention with routed and shared experts. Tests use scalar positions and separate expert projections. Multi-axis vision positions, raw image encoding and multi-token prediction remain unsupported.
- Qwen3-TTS inherits the Qwen3-VL graph in the reference. The tests cover model execution only. No audio codec is included.
- 102 workspace tests passed in dev and release before enabling Qwen3-TTS. All 63 llama tests then passed again in both profiles with Qwen3-TTS enabled. Strict Clippy and formatting passed.
- Granite MoE tests route two of four experts and add a separate shared SwiGLU expert. Granite SWA combines per-layer window and rotation patterns, attention sinks and a fused shared projection. Granite Hybrid alternates Mamba 2 and attention via per-layer KV head counts with dense FFNs.
- granite_attention_sinks checks a single-token window, sink logits of -1000, 0 and 1000, invalid shared widths and invalid window size. The scalar and online softmax outputs agree within 1e-5 for this fixture.
- Granite update verified with 103 passing workspace tests in each profile (dev and release), strict all-target all-feature Clippy, formatting and the source inventory audit.
- Granite Switch supports token substitution, causal adapter routing, seven stacked low-rank projections per layer and cache truncation. router_matches_causal_softmax compares prefix statistics with explicit softmax at three gains. switched_adapters checks slot selection, zero-delta equivalence, truncation and malformed projection shapes. Only synthetic token inputs have been tested.
- Granite Switch update verified with 105 workspace tests in each profile (dev and release), strict all-target all-feature Clippy, formatting and the source inventory audit.
- Added PhiMoE, OLMoE, PLaMo, Command R, Cohere 2 and OpenELM. expert_mass checks the difference between renormalized and unmodified selected expert weights. cohere_local_and_global verifies that only the global layer responds to a changed prefix when the local window covers one token.
- Arctic routes experts from the original layer input and runs its dense branch on the post-attention residual. DeepSeek v1 tests cover a leading dense layer, routed weight scaling and shared experts. These synthetic tests do not establish numerical parity with full checkpoints.
- 107 workspace tests passed in both dev and release with all eight additional CPU builders. Strict all-feature all-target Clippy, formatting and the 2,342-entry inventory audit passed.
- ChatGLM and GLM4 exercise fused SwiGLU. GLM4 also normalizes the attention and feed-forward branches before residual addition. GLM4-MoE supports sigmoid and softmax routing, optional normalization and shared experts. glm_expert_selection checks that correction biases affect ranking only. ERNIE 4.5 and ERNIE 4.5 MoE use adjacent rotary pairs. The MoE test uses one leading dense layer and three expert layers.
- These tests use synthetic text inputs with scalar positions. Independent spatial positions, multi-token prediction heads and production checkpoint parity remain unverified.
- GLM-DSA has full and shared indexers. shared_indexer_replay checks that a shared layer can omit index weights, uses the preceding full selection and reproduces logits after truncation. DeepSeek2-OCR covers the text decoder with full-width NeoX rotary attention and configurable expert routing. Image encoding, OCR output quality and full checkpoint comparisons are untested.
- MiniCPM3 uses a combined KV projection, a shared positional key suffix and distinct key and value widths. PaddleOCR exercises only the language decoder with scalar text positions. Neither path has been compared with full checkpoints.
- 109 workspace tests passed in dev and release. Strict all-feature all-target Clippy and formatting passed. The audit counted 2,342 source paths, 85 registered and tested builders and 103 pending dispatch entries.
- LFM2, LFM2-MoE and LFM3 alternate causal short convolutions and attention in the four-layer fixtures. LFM2-MoE includes dense and routed FFNs. LFM3 exercises local and global attention, per-head gates and optional paired post norms. causal_channel_order checks zero padding, channel order and kernel history by hand. shortconv_validation rejects inconsistent kernels and missing weights.
- These paths retain projected rows for truncation and replay. Non-causal and decision models remain unsupported. Synthetic tests do not establish numerical agreement on production checkpoints.
- Nemotron-H selects Mamba 2 when KV heads and feed-forward width are both zero. Other blocks use attention without rotary positions or a standalone squared ReLU feed-forward path. The synthetic layout excludes routed experts and multi-token prediction.
- Final verification on the same source revision passed 111 workspace tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. The audit counted 2,342 source paths, 89 tested builders and 99 pending entries.
- Falcon-H1 runs attention and Mamba 2 on the same normalized input. Both histories are committed together after a successful step. parallel_hybrid_history checks rollback, muting either branch, and omitted convolution bias versus an explicit zero bias.
- Nemotron-H-MoE tests use full-width routing, reduced-width experts and a full-width shared expert. nemotron_expert_layout covers malformed tensors. Multi-token prediction heads and production checkpoint comparisons remain untested.
- nemotron_layer_routing covers different active expert counts per FFN layer, rejects requests exceeding the local expert bank and checks that counts on non-FFN blocks do not affect logits.
- Final verification passed 114 workspace tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. The inventory audit matched 2,342 source paths, 91 tested builders and 97 pending entries.
- BailingMoE uses adjacent-pair rotary positions and shared experts. BailingMoE2 supports leading dense layers, per-head Q/K normalization and separate shared expert width. bailing_router_modes checks both router functions, weight normalization and invalid configurations.
- EXAONE 4 applies RMS normalization after attention and after the feed-forward branch. exaone_window exercises the 64-layer local attention pattern and rejection of NextN. No production checkpoint comparison yet.
- Verification passed 116 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 94 tested builders and 94 pending entries.
- EXAONE MoE applies head RMS normalization on both global and local layers. Only local layers use rotary positions. exaone_moe_global_heads varies the window and frequency base and checks a missing query norm. DOTS1 includes a dense prefix and shared experts with per-expert width.
- Hunyuan Dense and MoE normalize Q/K after rotation. hunyuan_frequency_base checks position zero, later positions and overflow for Dense NTK scaling. Hunyuan MoE uses full feed-forward width for routed experts and supports a separate shared width. Variable-width Hunyuan layers and production checkpoint parity remain unverified.
- Verification passed 118 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 98 tested builders and 90 pending entries.
- SmallThinker uses normalized top-k ReGLU experts and dense-first sliding attention. smallthinker_schedule checks the 4096 window override with short inputs, both gating functions and the local rotary base. The 4096-token cutoff has not been exercised directly.
- BitNet applies RMS normalization before the attention output and FFN down projections. bitnet_sub_norms verifies both required tensors. Tests use F32 inputs and weights.
- Apertus uses head Q/K normalization and xIELU. apertus_coefficients checks scalar and per-layer coefficients, malformed lengths and nonfinite values. LongRoPE and production checkpoint parity remain unverified.
- Verification passed 121 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 101 tested builders and 87 pending entries.
- Kimi Linear and BailingMoE3 alternate KDA and compressed MLA according to the KV head array. KDA keeps raw convolution inputs and a full recurrent matrix per token for exact rollback. This consumes memory proportional to sequence length.
- Kimi Linear uses low-rank softplus decay and output gates, normalized top-k routing and unrotated MLA channels. BailingMoE3 uses bounded sigmoid decay, per-head MLA gates and separate SwiGLU limits. kda_hybrid_controls checks malformed inputs and sensitivity to limits. NextN and real model comparisons remain open.
- Verification passed 122 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 103 tested builders and 85 pending entries.
- RWKV6Qwen2 uses gated linear attention with a decay-weighted key, grouped KV expansion, sigmoid output gating and a dense SwiGLU FFN. qrwkv_grouped_heads compares grouped weights with duplicated full-width projections and rejects incompatible head counts.
- ARWKV7 uses RMS normalization and dense SwiGLU with the RWKV7 recurrence. arwkv_gate_layout exercises both five- and six-stream interpolation and rejects incomplete gate pairs. Forward fixtures exercise prefix rollback. Production checkpoint parity remains unverified.
- Verification passed 124 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 105 tested builders and 83 pending entries.
- OpenAI MoE uses alternating sliding and global attention, attention sinks, top-k softmax over selected experts, projection biases and clipped SwiGLU. openai_selected_experts checks the effect of active and inactive biases, activation saturation and window size.
- MiniMax M2 normalizes the entire query and key projections before splitting heads. minimax_partial_rotary checks partial rotation, sigmoid and softmax routing and invalid configurations. Real checkpoint parity remains unverified.
- Verification passed 126 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 107 tested builders and 81 pending entries.
- AFMoE scales input embeddings, normalizes before and after each branch and gates attention channels before projection. afmoe_gates_and_windows checks default sigmoid routing, local windows and required tensors.
- MiniMax M3 uses partial rotary positions and clipped SwiGLU. The flash path caches index keys alongside KV rows. Per-group block maxima and local priority determine the visible positions. The non-flash path uses full attention. minimax_sparse_replay checks block selection and prefix rollback. The CPU implementation scans cached rows and does not implement the upstream batched gather kernel.
- Verification passed 128 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 109 tested builders and 79 pending entries.
- Step 3.5 uses half rotary dimensions on full layers and optional query/key normalization and sigmoid gating per head. step35_head_gates checks optional gates, local rotation, expert clipping and missing shared tensors.
- MiMo 2 supports distinct key and value widths, optional attention sinks and scaling after output projection. mimo_value_geometry checks an eight-channel key and six-channel value, invalid widths and scale handling. Both architectures use a per-layer attention pattern and detect routed layers from router weights. NextN remains unsupported.
- Verification passed 130 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 111 tested builders and 77 pending entries.
- Laguna supports full-first attention windows, softplus gates per head or per channel, a dense prefix and a shared expert with independent width. Mellum uses local-first windows and normalized softmax routing by default.
- windowed_yarn checks that YaRN affects global layers and leaves sliding layers unchanged. Tests use short synthetic F32 sequences. Long-context accuracy and real checkpoint parity remain unverified. Mellum NextN heads are unsupported.
- Verification passed 133 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Inventory matched 2,342 source paths, 113 tested builders and 75 pending entries.

## Cohere2MoE and MiniCPM5 MoE
- Added synthetic CPU forward, cached replay and online attention checks for both architectures. Cohere split and fused expert logits match exactly on the fixture. MiniCPM5 rejects missing attention gates and expert selection bias. Real checkpoint comparisons and Cohere NextN remain open.
- Verification passed 135 tests in each profile (dev and release), strict all-target all-feature Clippy and formatting. Audit matched 2,342 source paths, 106 decoders, nine encoders and 73 pending graphs.

## Flint
- Ported the CPU decoder with independent attention and rotary masks. Synthetic forward tests cover attention sinks, dense and routed layers, shared experts, cache replay and online attention. The mask regression checks independent logit changes, invalid lengths, nonbinary values and missing sink weights. Real checkpoint parity remains open.
- Passed 136 tests per profile (dev and release), strict all-target all-feature Clippy and formatting. Audit matched 2,342 source paths, 107 decoders, nine encoders and 72 pending graphs.

## Vexa release packaging
- All 24 workspace packages use vexa-prefixed names. Four public libraries are released in dependency order. The 19 placeholders and internal task runner remain private.
- GitHub release publication uses the crates-io environment and CARGO_REGISTRY_TOKEN. See RELEASING.md for setup and retry behavior.
- Both profiles passed 136 tests. Release build, strict Clippy, formatting and inventory audit passed. Verified four offline crate archives at 0.1.0 and in a simulated 0.2.0-rc.1 release. Three offline workflow tests passed. No live GitHub run or registry upload was performed. Name availability remains unverified.

## vLLM Decision2
- Added Model::decision_scores for one sequence, one question and multiple options. The Qwen3 backbone feeds separate LayerNorm projections, scaled dot product and GELU-erf scoring. The API accepts zero-based inclusive endpoints. Invalid endpoints return errors. Multi-sequence and padded span pooling remain open.
- Synthetic tests cover a closed-form numerical result, reordered options, query selection, online attention, missing bias, invalid endpoints and generation rejection. Real checkpoint parity remains unverified.
- Passed 138 tests per profile (dev and release), strict all-target all-feature Clippy, formatting and three offline release checks. Audit matched 2,342 source paths, 107 decoders, nine encoders, one scoring head and 71 pending graphs.

## Initial crates.io version
- All 24 Vexa packages and their internal dependencies are pinned to 0.0.0. The release tag must match the committed version. Automatic version rewriting is disabled.
- Four offline release tests passed. Cargo packaged and verified the four public libraries at 0.0.0 against a local dependency source. No upload or name reservation was performed.

## Clover MoE and README
- Added synthetic hybrid decoder coverage with interval and explicit layer masks, optional shared experts and invalid geometry checks. Production checkpoint parity remains open.
- README includes offline examples and searchable layout tables. Refresh the tables with python3 xtask/readme.py after changing dispatch. Detailed configuration notes moved to REFERENCE.md.
- Passed 139 tests per profile, strict Clippy, formatting, four offline release tests and all six examples. Inventory matched 2,342 source paths. Version remains 0.0.0.

## Jais, openPangu-Embedded and Llama Embed
- Tested Jais ALiBi and gate bias, Pangu projection bias and grouped cache replay. Llama Embed uses the dense encoder path with bidirectional attention. A later token changes the embedding of the first token. Real checkpoint parity remains open.
- Passed 141 tests in each profile, formatting, strict Clippy and four offline release tests. The audit matched 2,342 source paths, 110 decoders, ten encoders, one scoring head and 67 pending graphs.

## Dream, LLaDA and LLaDA-MoE
- Single-pass bidirectional CPU logits with per-position vocabulary rows. Iterative sampling and real checkpoint comparisons remain open.
- Synthetic tests cover dependence on earlier and later positions, repeatability, invalid inputs, rotary layouts, LLaDA factor handling, MoE expert width fallback and required Q/K normalization. The diffusion example returned token 80 at position 1 on a two-layer synthetic LLaDA fixture and rejected the causal tiny Llama model.
- Passed 143 tests per profile, formatting, strict Clippy and four offline release tests. The audit matched 2,342 source paths and 124 registered CPU paths. Version remains 0.0.0.

## Iterative diffusion generation
- Added deterministic fixed-length continuation for Dream, LLaDA and LLaDA-MoE. Block and timestep schedules support optional classifier-free guidance. Only unresolved positions in the active range need vocabulary projections. Mask tokens are excluded from predictions.
- Verified shift metadata, guidance math, schedule validation, repeatability and the denoise example on synthetic data. Stochastic sampling and real checkpoint comparisons remain open.
- Passed 146 tests per profile, strict Clippy, formatting and four release tests. The audit still counts 124 CPU paths. Version remains 0.0.0.

## MainCoder and Nanbeige
- MainCoder enforces full rotary width and normalizes query and key heads after rotation. Nanbeige repeats physical weights with independent logical KV slots and optional normalization between passes.
- Synthetic tests compare two shared passes against explicitly duplicated layers, check cache truncation and replay, and reject invalid loop counts and missing normalization weights. Production checkpoint parity remains open.
- 148 tests passed in both profiles. Strict Clippy, formatting and four offline release checks passed. The audit matched 2,342 source paths and 126 CPU paths.

## Talkie and Chameleon
- Talkie supports normalized input skip connections, per-head query gains and output scaling. Chameleon supports text-only inference with optional Q/K biases, Swin normalization and image-token suppression. Real checkpoint comparisons remain open.
- Passed 150 tests per profile, strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 128 CPU paths and 60 pending graphs.

### PLM CPU decoder
- Ported direct queries, normalized fused KV expansion, adjacent-pair suffix RoPE, squared ReLU and tied output. The cache stores expanded heads.
- Synthetic GGUF tests cover unequal widths, cache replay, missing queries and invalid dimensions. Real checkpoint comparison remains open.
- Passed 151 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 129 CPU paths and 59 pending graphs.

### Maple CPU decoder
- Added local-only rotary attention, global Q/K normalization and expert gate clamping before SiLU. Tested full rotary head width with synthetic GGUFs. Real checkpoint parity remains open.
- Covered mixed, local and global schedules, invalid masks, nonfinite limits and cache replay.
- Passed 152 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 130 CPU paths and 58 pending graphs.

### Bienenelfe-1 and Kolibri-1
- Shared the CPU decoder across both names. Added local rotary attention, post-normalization, biased top-k selection and a shared expert.
- Synthetic GGUF tests cover alias equivalence, routing bias, gating modes, normalization, cache replay and invalid expert settings. Real checkpoint parity remains open.
- Passed 153 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 132 CPU paths and 56 pending graphs.

### Domyn Edge CPU decoder
- Added independent window and rotary masks, partial local RoPE, per-layer attention scaling, unweighted query RMS and learned key gains.
- Synthetic GGUF tests cover mixed head widths, cache replay, separate mask changes and invalid dimensions. Real checkpoint parity remains open.
- Passed 154 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 133 CPU paths and 55 pending graphs.

### Maion Coder CPU decoder
- Added interleaved dense and latent MoE blocks with full-width routing, per-layer expert counts and local rotary attention.
- Synthetic GGUF tests cover active expert counts, missing projections, incorrect latent dimensions, invalid schedules and cache replay. Real checkpoint parity remains open.
- Passed 155 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 134 CPU paths and 54 pending graphs.

### Ergo CPU decoder
- Added squared ReLU, per-channel residual gains, local rotary attention and separate normalization for routed and shared experts.
- Synthetic GGUF tests cover routing modes, window schedules, residual and expert gains, dense layer counts and cache replay. Real checkpoint parity remains open.
- Passed 156 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 135 CPU paths and 53 pending graphs.

### Spark 2.5 and Mistral 4 CPU decoders
- Added Spark per-head gates, local rotary settings and approximate erf GeGLU. Reused the DeepSeek 2 graph for Mistral 4 with split latent projections and unscaled RoPE.
- Synthetic GGUF tests cover variable head counts, window masks, missing projections, cache replay and matching Mistral 4 and DeepSeek 2 logits. Real checkpoint parity remains open.
- Passed 158 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 137 CPU paths and 51 pending graphs.

### Hunyuan-VL text decoder
- Added text-only M-RoPE with a zero fourth coordinate, NTK scaling and post-rotation RMS normalization. Single-expert Hunyuan metadata selects dense layers.
- Synthetic GGUF tests cover section layouts, dense equivalence, cache replay and invalid metadata. Image support and real checkpoint parity remain open.
- Passed 159 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 138 CPU paths and 50 pending graphs.

### RND1 diffusion
- Added full-sequence CPU scoring and iterative generation with normalized top-k expert routing. Predictions default to the preceding row unless GGUF metadata overrides the shift.
- Synthetic GGUF tests cover tied embeddings, expert width fallback, top-k invariance, bidirectional context and both shift settings. Real checkpoint parity remains open.
- Passed 161 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 139 CPU paths and 49 pending graphs.

### CogVLM CPU decoder
- Routed tokens and projected visual embeddings through separate fused attention and SwiGLU projections with shared cache history and fixed-base RoPE.
- Synthetic GGUF tests compare visual logits with mirrored text weights and check text continuation after state restore. Raw image processing, the vision projector and real checkpoint parity remain open.
- Passed 162 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 140 CPU paths and 48 pending graphs.

### PLaMo 3 CPU decoder
- Added fused QKV and SwiGLU projections, unequal key and value widths, post-normalization and optional sliding windows.
- Synthetic GGUF tests cover default and explicit schedules, disabled windows, cache replay and invalid layouts. Real checkpoint parity remains open.
- Passed 163 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 141 CPU paths and 47 pending graphs.

### Moshi CPU backbone
- Added uniform sliding-window attention and negative-infinity padding for input-only vocabulary entries. History remains available for replay.
- Synthetic GGUF tests cover short and full text heads, greedy generation, projected frame inputs and window reach. Raw audio processing and real checkpoint parity remain open.
- Passed 165 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 142 CPU paths and 46 pending graphs.

### Moshi sliding KV cache
- Replaced full Moshi KV history with per-layer rings. Session::cached_rows reports resident rows independently of logical length. Equal positions share the window. Inputs and positions are retained for lazy replay after rewind.
- Tested 60 tokens with a three-position window, both attention modes, rollback after eviction, repeated positions and projected frames. Total input history still grows with the prefix.
- Passed 167 tests per profile (dev and release), strict Clippy, formatting and four offline release tests. The audit matched 2,342 source paths, 142 CPU paths and 46 pending graphs.

### Per-layer sliding KV retention
- Extended eviction to eight additional decoder families with independent local and global layers. Rewind checks all layers, including when the first layer keeps the full prefix. Session::cached_rows_for_layer exposes individual row counts.
- Compared 210 Spark2.5 output vectors against the prior full-history Rust implementation across two mixed layouts and one global layout in both attention modes. All matched exactly. The regression test checks residency, rewind and failed prompt rollback.
- Global rows and replay inputs still grow with sequence length. Shared KV and recurrent paths are unchanged.
- Passed 168 tests in each of dev and release, strict Clippy, formatting, source audit and four offline release tests.

### Gemma sliding windows and shared KV
- Gemma 2, 3 and 4 now evict local history per owner. Gemma 4 readers reuse the owner's ring and pending entry without appending empty rows. Rewind ignores unused reader buffers.
- Added Session::cache_owner and Session::total_cached_rows. Tested row counts, early and late rewind, rollback and both attention modes. All 96 output vectors on synthetic fixtures matched the previous Rust implementation exactly. No production checkpoint comparison was performed.
- Passed 169 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.

### Windowed expert decoder caches
- Enabled local KV eviction for Flint, Granite SWA, OpenAI MoE, MiMo2 and Step3.5. Global layers retain the prefix. Attention sinks remain independent of KV storage.
- Compared 230 logit vectors from synthetic models against the previous full-history Rust path. All matched exactly. The regression test compares both attention modes at every step and checks row counts, rewind and rollback after an invalid token.
- At 23 distinct positions, each four-layer fixture retained 50 of the original 92 KV rows. This count excludes replay inputs and does not measure total memory.
- Passed 170 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.

### Liquid short-convolution rings
- LFM2, LFM2-MoE and LFM3 store at most K−1 projected rows per causal convolution and consume wrapped slices in chronological order. Eviction occurs after a successful forward pass. Local attention in mixed LFM2 and LFM3 graphs uses position windows independently.
- All 210 output vectors from three synthetic models and two attention modes matched the earlier full-history Rust path. Regression coverage includes rewind, invalid prompt rollback, repeated and skipped positions and an embedding input.
- Replay inputs, positions and global attention still grow with sequence length. Production checkpoints remain unverified.
- Passed 172 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.

### Llama 4 chunked KV cache
- Local layers retire the previous aligned 8,192-position block on a successful transition. Global layers retain the prefix. Session::decode_at accepts nondecreasing explicit positions.
- Compared 60 logit vectors against the previous full-history Rust path on synthetic fixtures with missing, zero and positive window metadata in both attention modes. All matched exactly. Covered sparse and repeated positions, boundary failures, rewind and rollback.
- Global history and replay inputs still grow. Production checkpoint parity remains unverified.
- Passed 173 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.

### Recurrent state retention
- RWKV keeps a single state row per layer. SSM, gated delta and KDA paths retain the newest state matrix and the convolution input tail. Falcon-H1 bounds only its parallel SSM buffers. Truncated sessions replay their inputs on the next append.
- Compared 578 output vectors from 17 synthetic decoder variants against the previous full-history Rust path. All matched exactly. The grouped forward test checks row counts, multiple rewinds and invalid prompt rollback in both attention modes.
- Replay inputs, positions and global attention can still grow with the prefix. Production checkpoint parity and total allocation savings remain unmeasured.
- Passed 173 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.

### Layer-based cache selection
- Replaced the decoder allowlist with a per-layer decision based on the resolved attention window, chunk mode and short convolution. Sparse indexes, latent attention and recurrent kernels retain their separate paths.
- Checked Cohere2, Cohere2MoE, Laguna, Mellum, AFMoE, EXAONE MoE, OLMo2 and SmallThinker. All 144 logit vectors on synthetic inputs matched the prior Rust implementation in the before/after comparison. Regression tests exercise both attention modes, repeated positions, gaps, rollback and rewind.
- Global rows and replay inputs still grow with the prefix. Production checkpoint parity remains unverified.
- Passed 174 tests per profile (dev and release), strict Clippy, formatting, source audit and four offline release tests.
