//! Deterministic one-layer Llama fixture for CPU parity tests.
use gguf::{Model, Tensor, Value::*};
pub(super) fn build() -> std::io::Result<Vec<u8>> {
    let mut seed = 73u32;
    let spec = [
        ("token_embd.weight", 32, 128),
        ("blk.0.attn_norm.weight", 32, 1),
        ("blk.0.attn_q.weight", 32, 32),
        ("blk.0.attn_k.weight", 32, 32),
        ("blk.0.attn_v.weight", 32, 32),
        ("blk.0.attn_output.weight", 32, 32),
        ("blk.0.ffn_norm.weight", 32, 1),
        ("blk.0.ffn_gate.weight", 32, 64),
        ("blk.0.ffn_up.weight", 32, 64),
        ("blk.0.ffn_down.weight", 64, 32),
        ("output_norm.weight", 32, 1),
        ("output.weight", 32, 128),
    ];
    let data: Vec<Vec<u8>> = spec
        .iter()
        .map(|&(_, a, b)| {
            (0..a * b)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = (seed >> 16) as f32 / 65536. - 0.5;
                    if b == 1 { 1. + v * 0.1 } else { v * 0.375 }.to_le_bytes()
                })
                .collect()
        })
        .collect();
    let tokens: Vec<_> = (0..128).map(|i| format!("token{i}")).collect();
    let model = Model {
        metadata: vec![
            ("general.architecture", Bytes(b"llama")),
            ("general.name", Bytes(b"tiny-random-73")),
            ("llama.block_count", U32(1)),
            ("llama.embedding_length", U32(32)),
            ("llama.feed_forward_length", U32(64)),
            ("llama.context_length", U32(64)),
            ("llama.attention.head_count", U32(1)),
            ("llama.attention.head_count_kv", U32(1)),
            ("llama.attention.layer_norm_rms_epsilon", F32(1e-5)),
            ("llama.rope.freq_base", F32(10000.)),
            ("llama.rope.dimension_count", U32(32)),
            ("tokenizer.ggml.model", Bytes(b"llama")),
            (
                "tokenizer.ggml.tokens",
                Array(8, tokens.iter().map(|s| Bytes(s.as_bytes())).collect()),
            ),
            (
                "tokenizer.ggml.scores",
                Array(6, (0..128).map(|_| F32(0.)).collect()),
            ),
            (
                "tokenizer.ggml.token_type",
                Array(5, (0..128).map(|_| I32(1)).collect()),
            ),
        ],
        tensors: spec
            .iter()
            .zip(&data)
            .map(|(&(name, a, b), data)| Tensor {
                name,
                dims: if b == 1 { vec![a] } else { vec![a, b] },
                dtype: 0,
                data,
            })
            .collect(),
        ..Model::default()
    };
    model.encode()
}
#[test]
fn reproducible() -> std::io::Result<()> {
    assert_eq!(
        build()?,
        include_bytes!("../../tests/fixtures/tiny.gguf").as_slice()
    );
    Ok(())
}
