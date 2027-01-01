<div align="center">

# Vexa · llama-rs

**Inspect GGUF files, generate tokens and compare embeddings in Rust.**

![Rust](https://img.shields.io/badge/Rust-1.85%2B-b54d2d?style=flat-square&logo=rust&logoColor=white)
![GGUF](https://img.shields.io/badge/GGUF-v2%20%2F%20v3-087c72?style=flat-square)
![Backend](https://img.shields.io/badge/Backend-CPU-4058a1?style=flat-square)
[![MIT license](https://img.shields.io/badge/License-MIT-555866?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Support](#support) · [Examples](#examples) · [Model layouts](#model-layouts) · [Crates](#crates)

</div>

## Quick start

Run these commands from the workspace root with Rust 1.85.0. The repository includes a tiny Llama model and vendored dependencies, so the first run works offline.

```sh
cargo run --quiet --offline --locked -p vexa-llama-rs --example inspect_gguf
cargo run --quiet --offline --locked -p vexa-llama-rs --example simple_generate
```

```text
llama  128 tokens  9 architecture fields
Known layout checks passed.
[50, 96, 44, 36, 25, 101, 36, 50, 38, 55, 9, 36, 38, 55, 9, 76]
```

The [tiny model](tests/fixtures/tiny.gguf) has synthetic weights. Its repeatable token IDs let you check that loading and decoding work on your machine.

## Support

| Capability | Status | What you can do |
| :--- | :--- | :--- |
| [GGUF](crates/gguf) | **v2 and v3** | Read and write metadata, validate tensor layouts and access tensor bytes. |
| [Tokenization](crates/llama/src/tokenizer) | **Selected vocabularies** | Encode and decode BPE, SentencePiece, WordPiece, UGM, RWKV and PLaMo 2/3 text. |
| [Generation](crates/llama/tests/layouts.rs) | **127 decoder layouts** | Compute logits, decode incrementally, reuse cached tokens and replay a branch. |
| [Embeddings](crates/llama/tests/encoders.rs) | **10 encoder layouts** | Encode complete sequences, pool vectors and compare cosine similarity. |
| [Diffusion](crates/llama/src/runtime/diffusion.rs) | **4 layouts** | Score all positions or generate a fixed-length continuation with greedy denoising. |
| [Option scoring](crates/llama/src/runtime/decision.rs) | **Decision2** | Score multiple answers to one question in a single sequence. |
| [Batching](crates/llama/examples/batched.rs) | **CPU** | Process independent prompts together and select outputs by sequence. |
| [Quantization](crates/ggml-cpu/src/quant) | **37 storage types** | Encode and decode rows and compute scalar dot products. |
| GPU execution | **Unavailable** | The backend crates are placeholders. |
| Image and audio input | **Unavailable** | CogVLM and Moshi accept precomputed visual and audio-frame embeddings respectively. Raw images and audio require external preprocessing. |

> [!NOTE]
> Vexa is an in-progress Rust port of llama.cpp 1.2.0. Small test models exercise **142 of 188** recognized architecture names. A passing layout test covers a specific configuration. Check your model’s tokenizer, tensor shapes and quantization before relying on its output.

## Examples

### Generate from a local model

Replace `./model.gguf` with a compatible file. The inspector checks metadata and known tensor declarations before you attempt inference.

```sh
cargo run --release -p vexa-llama-rs --example inspect_gguf -- ./model.gguf
cargo run --release -p vexa-llama-rs --example simple_generate -- ./model.gguf "The capital of Spain is"
```

### Reuse a prompt in Rust

Run [the replay example](crates/llama/examples/replay.rs) with `cargo run --offline -p vexa-llama-rs --example replay` from the workspace root.

```rust
use vexa_llama_rs::Model;

fn main() -> std::io::Result<()> {
    let model = Model::load("tests/fixtures/tiny.gguf", Default::default())?;
    let mut session = model.session(false)?;
    session.extend(&[1, 50])?;

    let first = session.decode(96)?;
    session.truncate(2);
    let replay = session.decode(96)?;

    assert_eq!(first, replay);
    println!("Replayed {} logits", replay.len());
    Ok(())
}
```

### Generate a continuation with Dream or LLaDA

The [denoise example](crates/llama/examples/denoise.rs) takes a GGUF path, the mask token ID, the number of new tokens, the step count and the prompt IDs. Here the model fills eight positions over four steps, starting from prompt IDs `1 3`. Replace `127` with your model’s mask ID and use prompt IDs from its tokenizer.

```sh
cargo run --offline -p vexa-llama-rs --example denoise -- ./llada.gguf 127 8 4 1 3
```

The example prints only the generated IDs. For blockwise generation and prompt guidance, see the [diffusion reference](REFERENCE.md#diffusion-generation).

### Score one masked position

The [diffusion example](crates/llama/examples/diffusion.rs) accepts a Dream, LLaDA or LLaDA-MoE GGUF path, a zero-based position and a sequence of token IDs. Replace the sample IDs with your tokenized input, including your model’s mask ID at the selected position. This example scores the second token in one pass.

```sh
cargo run --offline -p vexa-llama-rs --example diffusion -- ./llada.gguf 1 1 2 3
```

### Run the bundled demos

| Example | Command | Result on the tiny model |
| :--- | :--- | :--- |
| [Two prompts](crates/llama/examples/batched.rs) | `cargo run --offline -p vexa-llama-rs --example batched` | Next tokens `96` and `3` |
| [Mean pooling](crates/llama/examples/embeddings.rs) | `cargo run --offline -p vexa-llama-rs --example embeddings` | Cosine similarity ≈ `0.7671` |
| [Seeded sampling](crates/llama/examples/chat.rs) | `cargo run --offline -p vexa-llama-rs --example chat` | 16 token IDs sampled from the top 40 |

## Model layouts

Find your file’s `general.architecture` value in the tables below. The [implementation reference](REFERENCE.md) describes configuration limits and individual model families.

<!-- layouts -->
<details>
<summary><strong>CPU decoders</strong> · 127</summary>

| Initial | GGUF architecture names |
| :---: | :--- |
| **A** | `afmoe` · `apertus` · `arcee` · `arctic` · `arwkv7` |
| **B** | `baichuan` · `bailingmoe` · `bailingmoe2` · `bailingmoe3` · `bienenelfe1` · `bitnet` · `bloom` |
| **C** | `chameleon` · `chatglm` · `clover_moe` · `codeshell` · `cogvlm` · `cohere2` · `cohere2moe` · `command-r` |
| **D** | `dbrx` · `deci` · `deepseek` · `deepseek2` · `deepseek2-ocr` · `deepseek32` · `domynedge` · `dots1` |
| **E** | `ergo` · `ernie4_5` · `ernie4_5-moe` · `exaone` · `exaone-moe` · `exaone4` |
| **F** | `falcon` · `falcon-h1` · `flint` |
| **G** | `gemma` · `gemma2` · `gemma3` · `gemma4` · `glm-dsa` · `glm4` · `glm4moe` · `gpt-oss` · `gpt2` · `gptneox` · `granite` · `granite_swa` · `granitehybrid` · `granitemoe` · `graniteswitch` · `grok` |
| **H** | `hunyuan-dense` · `hunyuan-moe` · `hunyuan_vl` |
| **I** | `internlm2` |
| **J** | `jais` · `jais2` · `jamba` |
| **K** | `kimi-linear` · `kolibri1` |
| **L** | `laguna` · `lfm2` · `lfm2moe` · `lfm3` · `llama` · `llama4` |
| **M** | `maincoder` · `maion-coder` · `mamba` · `mamba2` · `maple` · `mellum` · `mimo2` · `minicpm` · `minicpm3` · `minicpm5_moe` · `minimax-m2` · `minimax-m3` · `mistral3` · `mistral4` · `moshi` · `mpt` |
| **N** | `nanbeige` · `nemotron` · `nemotron_h` · `nemotron_h_moe` |
| **O** | `olmo` · `olmo2` · `olmoe` · `openelm` · `orion` |
| **P** | `paddleocr` · `pangu-embedded` · `phi2` · `phi3` · `phimoe` · `plamo` · `plamo3` · `plm` |
| **Q** | `qwen` · `qwen2` · `qwen2moe` · `qwen2vl` · `qwen3` · `qwen35` · `qwen35moe` · `qwen3moe` · `qwen3next` · `qwen3tts` · `qwen3vl` · `qwen3vlmoe` |
| **R** | `refact` · `rwkv6` · `rwkv6qwen2` · `rwkv7` |
| **S** | `seed_oss` · `smallthinker` · `smollm3` · `spark2_5` · `stablelm` · `starcoder` · `starcoder2` · `step35` |
| **T** | `talkie` |
| **X** | `xverse` |

</details>

<details>
<summary><strong>Encoders</strong> · 10</summary>

| Initial | GGUF architecture names |
| :---: | :--- |
| **B** | `bert` |
| **E** | `eurobert` |
| **G** | `gemma-embedding` |
| **J** | `jina-bert-v2` · `jina-bert-v3` |
| **L** | `llama-embed` |
| **M** | `modern-bert` |
| **N** | `neo-bert` · `nomic-bert` · `nomic-bert-moe` |

</details>

<details>
<summary><strong>Option scoring</strong> · 1</summary>

| Initial | GGUF architecture names |
| :---: | :--- |
| **V** | `vllm-decision2` |

</details>

<details>
<summary><strong>Diffusion</strong> · 4</summary>

| Initial | GGUF architecture names |
| :---: | :--- |
| **D** | `dream` |
| **L** | `llada` · `llada-moe` |
| **R** | `rnd1` |

</details>

<details>
<summary><strong>Recognized names without an execution graph</strong> · 46</summary>

| Initial | GGUF architecture names |
| :---: | :--- |
| **B** | `beam` |
| **C** | `clef` · `clef-omni` · `clef2` · `clip` · `cohere_asr_v2` |
| **D** | `deepseek4` · `deepseek41` · `dflash` · `dots3note` |
| **E** | `eagle3` |
| **G** | `gemma-embedding2` · `gemma3n` · `gemma4-assistant` · `glm5-next` · `gptj` · `grovemoe` |
| **H** | `hrm_text` · `hy_v3` · `hy_v4` · `hy_v4_flash` |
| **I** | `inkling2` · `inkling2_loop` |
| **K** | `k2-horizon` · `kimi-k3` · `kimi-k31` · `kokoro` |
| **L** | `limite` |
| **M** | `metis16` · `minimax-01` · `mistral-large4` · `muse-glimmer` · `muse-spark` |
| **P** | `plamo2` · `pockettts` |
| **Q** | `qwen4exp` |
| **R** | `raon1` · `ricursive` |
| **S** | `sensenova_u1` |
| **T** | `t5` · `t5encoder` · `tiny-voca` |
| **W** | `wavtokenizer-dec` |
| **X** | `xing4_0` |
| **Z** | `zaya1` · `zonos3` |

</details>
<!-- /layouts -->

## Crates

| Package | Role |
| :--- | :--- |
| [`vexa-llama-rs`](crates/llama) | Model loading, tokenization, sessions, batching and inference |
| [`vexa-gguf`](crates/gguf) | GGUF containers, metadata and tensor data |
| [`vexa-ggml`](crates/ggml) | Tensor types and computation graphs |
| [`vexa-ggml-cpu`](crates/ggml-cpu) | CPU kernels, quantization and scheduling |
