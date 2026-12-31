use gguf::Value;
use std::io::Result;
use vexa_llama_rs::{Model, ModelParams};
const TINY: &[u8] = include_bytes!("../../../tests/fixtures/tiny.gguf");
fn validate(m: &gguf::Model<'_>) -> Result<()> {
    Model::load_from_reader(
        m.encode()?.as_slice(),
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )?
    .validate_dense()
}
#[test]
fn dense_layers() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    m.tensors.retain(|t| t.name != "output.weight");
    let idx = m
        .metadata
        .iter()
        .position(|x| x.0 == "llama.feed_forward_length")
        .unwrap();
    m.metadata[idx].1 = Value::Array(4, vec![Value::U32(64)]);
    validate(&m)?;
    m.metadata[idx].1 = Value::Array(4, vec![Value::U32(64), Value::U32(64)]);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("llama.feed_forward_length")
    );
    m.metadata[idx].1 = Value::U32(32);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("blk.0.ffn_gate.weight")
    );
    Ok(())
}
#[test]
fn dense_missing() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    m.tensors.retain(|t| t.name != "blk.0.attn_v.weight");
    let bytes = m.encode()?;
    let err = Model::load_from_reader(bytes.as_slice(), Default::default())
        .err()
        .unwrap();
    assert_eq!(err.to_string(), "missing tensor blk.0.attn_v.weight");
    Ok(())
}
#[test]
fn dense_qwen() -> Result<()> {
    for arch in [b"qwen2", b"qwen3"] {
        let mut bytes = TINY.to_vec();
        let boundary = TINY
            .windows(20)
            .position(|w| w == b"tokenizer.ggml.model")
            .unwrap();
        for pos in TINY[..boundary]
            .windows(5)
            .enumerate()
            .filter_map(|(i, w)| (w == b"llama").then_some(i))
        {
            bytes[pos..pos + 5].copy_from_slice(arch);
        }
        let mut m = gguf::Model::parse(&bytes)?;
        if arch == b"qwen3" {
            for name in ["blk.0.attn_k_norm.weight", "blk.0.attn_q_norm.weight"] {
                assert!(validate(&m).unwrap_err().to_string().contains(name));
                let norm = m
                    .tensors
                    .iter()
                    .find(|t| t.name == "output_norm.weight")
                    .unwrap();
                m.tensors.push(gguf::Tensor {
                    name,
                    dims: norm.dims.clone(),
                    dtype: norm.dtype,
                    data: norm.data,
                });
            }
        }
        validate(&m)?;
    }
    Ok(())
}

fn append(m: &mut gguf::Model<'static>, name: &'static str, dims: &[u64]) {
    static ZEROS: [u8; 12288] = [0; 12288];
    m.tensors.push(gguf::Tensor {
        name,
        dims: dims.to_vec(),
        dtype: 0,
        data: &ZEROS[..4 * dims.iter().product::<u64>() as usize],
    });
}
#[test]
fn dense_gpt2() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    m.metadata.retain(|(k, _)| !k.starts_with("llama."));
    for (k, v) in &mut m.metadata {
        if *k == "general.architecture" {
            *v = Value::Bytes(b"gpt2")
        }
    }
    m.metadata.extend([
        ("gpt2.block_count", Value::U32(1)),
        ("gpt2.context_length", Value::U32(64)),
        ("gpt2.embedding_length", Value::U32(32)),
        ("gpt2.feed_forward_length", Value::U32(64)),
        ("gpt2.attention.head_count", Value::U32(4)),
        ("gpt2.attention.layer_norm_epsilon", Value::F32(1e-5)),
    ]);
    m.tensors.retain(|t| {
        !matches!(
            t.name,
            "blk.0.attn_q.weight"
                | "blk.0.attn_k.weight"
                | "blk.0.attn_v.weight"
                | "blk.0.ffn_gate.weight"
                | "output.weight"
        )
    });
    append(&mut m, "position_embd.weight", &[32, 64]);
    append(&mut m, "blk.0.attn_qkv.weight", &[32, 96]);
    for name in [
        "output_norm.bias",
        "blk.0.attn_norm.bias",
        "blk.0.attn_output.bias",
        "blk.0.ffn_norm.bias",
        "blk.0.ffn_down.bias",
    ] {
        append(&mut m, name, &[32]);
    }
    append(&mut m, "blk.0.ffn_up.bias", &[64]);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("blk.0.attn_qkv.bias")
    );
    append(&mut m, "blk.0.attn_qkv.bias", &[96]);
    validate(&m)?;
    append(&mut m, "output.bias", &[32]);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("output.bias")
    );
    Ok(())
}

#[test]
fn dense_rope() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    append(&mut m, "rope_freqs.weight", &[16]);
    append(&mut m, "blk.0.ffn_up.bias", &[64]);
    validate(&m)?;
    for (name, value) in [
        ("llama.rope.dimension_count", Value::U32(16)),
        ("llama.rope.freq_base", Value::F32(f32::INFINITY)),
    ] {
        let i = m.metadata.iter().position(|(k, _)| *k == name).unwrap();
        let old = std::mem::replace(&mut m.metadata[i].1, value);
        assert!(validate(&m).unwrap_err().to_string().contains(name));
        m.metadata[i].1 = old;
    }
    append(&mut m, "blk.0.attn_k.bias", &[16]);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("blk.0.attn_k.bias")
    );
    m.tensors.pop();
    m.metadata
        .push(("llama.rope.scaling.type", Value::Bytes(b"longrope")));
    append(&mut m, "rope_factors_long.weight", &[16]);
    append(&mut m, "rope_factors_short.weight", &[16]);
    validate(&m)?;
    m.tensors.pop();
    append(&mut m, "rope_factors_short.weight", &[32]);
    assert!(
        validate(&m)
            .unwrap_err()
            .to_string()
            .contains("rope_factors_short.weight")
    );
    Ok(())
}
