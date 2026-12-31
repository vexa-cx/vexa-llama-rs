//! Dense tensor layouts and layer parameters from src/models/*.cpp.
use super::{Arch, HashMap, Result, Value, invalid, io};

use Arch::*;

/// Dimensions and attention settings resolved for one validated transformer block.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseLayer {
    /// Query head count.
    pub heads: u64,
    /// Number of key/value heads.
    pub kv_heads: u64,
    /// Inner dimension of the feed-forward projections.
    pub feed_forward: u64,
    /// Local attention window in tokens, absent for full attention.
    pub window: Option<u64>,
    /// Rotary frequency base, absent for layers without rotary embeddings.
    pub rope_base: Option<f32>,
}
pub(super) fn supports(arch: Arch) -> bool {
    matches!(
        arch,
        LLAMA
            | LLAMA_EMBED
            | GPT2
            | QWEN2
            | QWEN3
            | GEMMA
            | GEMMA2
            | GEMMA3
            | GEMMA_EMBEDDING
            | OLMO
            | OLMO2
            | INTERNLM2
            | SMOLLM3
            | GRANITE
            | MINICPM
            | MISTRAL3
    )
}

// mirrors: src/llama-model.cpp::load_hparams and create_tensor_qkv
pub(crate) fn validate(
    file: &gguf::Model<'_>,
    arch: Arch,
    vocab: usize,
) -> Result<Vec<DenseLayer>> {
    let unsupported = || {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported dense layout: {}", arch.name()),
        )
    };
    if !supports(arch) {
        return Err(unsupported());
    }
    let meta: HashMap<_, _> = file.metadata.iter().map(|(k, v)| (*k, v)).collect();
    let key = |s: &str| format!("{}.{s}", arch.name());
    let number = |s: &str, layer: Option<usize>, fallback: Option<u64>| {
        let k = key(s);
        let value = match meta.get(k.as_str()).copied() {
            Some(Value::Array(4 | 5 | 7, a)) if layer.is_some() => {
                if !matches!(meta.get(key("block_count").as_str()),Some(Value::U32(n)) if *n as usize==a.len())
                {
                    return Err(invalid(&k));
                }
                a.get(layer.unwrap_or_default())
            }
            v => v,
        };
        match value {
            Some(Value::U32(n)) => Ok(u64::from(*n)),
            Some(Value::I32(n)) if layer.is_some() && *n >= 0 => Ok(*n as u64),
            Some(Value::Bool(b)) if s == "attention.sliding_window_pattern" && layer.is_some() => {
                Ok(u64::from(*b))
            }
            None => fallback.ok_or_else(|| invalid(&k)),
            _ => Err(invalid(&k)),
        }
    };
    if number("expert_count", None, Some(0))? != 0 {
        return Err(unsupported());
    }
    let positive = |s: &str, i, default| {
        number(s, i, default).and_then(|n| if n > 0 { Ok(n) } else { Err(invalid(&key(s))) })
    };
    let layers = positive("block_count", None, None)?;
    let d = positive("embedding_length", None, None)?;
    let gpt = arch == Arch::GPT2;
    let context = positive("context_length", None, None)?;
    let eps = key(if gpt || arch == OLMO {
        "attention.layer_norm_epsilon"
    } else {
        "attention.layer_norm_rms_epsilon"
    });
    if !matches!(meta.get(eps.as_str()),Some(Value::F32(x)) if x.is_finite() && *x>0.) {
        return Err(invalid(&eps));
    }
    let float = |suffix: &str, default: Option<f32>| {
        let k = key(suffix);
        match meta.get(k.as_str()) {
            Some(Value::F32(f)) if f.is_finite() => Ok(*f),
            None => default.ok_or_else(|| invalid(&k)),
            _ => Err(invalid(&k)),
        }
    };
    let scales: &[&str] = match arch {
        GEMMA2 => &["attn_logit_softcapping", "final_logit_softcapping"],
        GEMMA3 => &["final_logit_softcapping"],
        OLMO => &["attention.clamp_kqv"],
        MINICPM => &["embedding_scale", "residual_scale", "logit_scale"],
        GRANITE => {
            float("logit_scale", None)?;
            number("expert_shared_feed_forward_length", None, Some(0))?;
            if !matches!(
                meta.get(key("rope.scaling.finetuned").as_str()),
                None | Some(Value::Bool(_))
            ) {
                return Err(invalid(&key("rope.scaling.finetuned")));
            }
            &["embedding_scale", "residual_scale", "attention.scale"]
        }
        MISTRAL3 => {
            number("realtime_delay_tokens", None, Some(0))?;
            &[
                "attention.temperature_scale",
                "rope.scaling.yarn_log_multiplier",
            ]
        }
        _ => &[],
    };
    for scale in scales {
        float(scale, Some(0.))?;
    }
    let llama_style = matches!(arch, LLAMA | LLAMA_EMBED | GRANITE | MINICPM | MISTRAL3);
    let pre_norm = !matches!(arch, OLMO | OLMO2);
    let post_norm = matches!(arch, GEMMA2 | GEMMA3 | GEMMA_EMBEDDING | OLMO2);
    let window = match arch {
        GEMMA2 => number("attention.sliding_window", None, Some(4096))?,
        GEMMA_EMBEDDING => positive("attention.sliding_window", None, None)?,
        GEMMA3 | OLMO2 => number("attention.sliding_window", None, Some(0))?,
        _ => 0,
    };
    let base = if gpt {
        0.
    } else {
        float("rope.freq_base", Some(10000.))?
    };
    let local_base = if window > 0 {
        float(
            "rope.freq_base_swa",
            Some(if matches!(arch, GEMMA2 | OLMO2) {
                base
            } else {
                10000.
            }),
        )?
    } else {
        base
    };
    if local_base <= 0. && window > 0 {
        return Err(invalid(&key("rope.freq_base_swa")));
    }
    let mut resolved = Vec::new();
    let vocab = if vocab == 0 {
        positive("vocab_size", None, None)?
    } else {
        vocab as u64
    };
    let tensors: HashMap<_, _> = file
        .tensors
        .iter()
        .map(|t| (t.name, t.dims.as_slice()))
        .collect();
    let check = |name: &str, dims: &[u64]| match tensors.get(name) {
        Some(&actual) if actual == dims => Ok(()),
        Some(actual) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected {dims:?}, got {actual:?}"),
        )),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing tensor {name}"),
        )),
    };
    check("token_embd.weight", &[d, vocab])?;
    if arch != OLMO {
        check("output_norm.weight", &[d])?;
    }
    if arch == GEMMA_EMBEDDING {
        for field in ["dense_2_feat_in", "dense_3_feat_out"] {
            let dim = number(field, None, Some(0))?;
            if dim != 0 && dim != d {
                return Err(invalid(&key(field)));
            }
        }
        let out = number("dense_2_feat_out", None, Some(0))?;
        let input = number("dense_3_feat_in", None, Some(0))?;
        if tensors.contains_key("dense_2.weight") {
            check("dense_2.weight", &[d, out])?
        }
        if tensors.contains_key("dense_3.weight") {
            check("dense_3.weight", &[input, d])?
        }
    }
    if matches!(arch, OLMO2 | INTERNLM2) || tensors.contains_key("output.weight") {
        check("output.weight", &[d, vocab])?
    }
    let first = positive("attention.head_count", Some(0), None)?;
    let width = positive("attention.key_length", None, Some(d / first))?;
    let value = positive("attention.value_length", None, Some(d / first))?;
    let optional = |name: &str, n: u64| {
        if tensors.contains_key(name) {
            check(name, &[n])
        } else {
            Ok(())
        }
    };
    if gpt {
        check("position_embd.weight", &[d, context])?;
        check("output_norm.bias", &[d])?;
    } else {
        let rot = positive("rope.dimension_count", None, Some(width))?;
        if rot > width || rot % 2 != 0 || (arch == Arch::LLAMA && rot != width) {
            return Err(invalid(&key("rope.dimension_count")));
        }
        if base <= 0. {
            return Err(invalid(&key("rope.freq_base")));
        }
        if llama_style {
            match meta.get(key("rope.scaling.type").as_str()) {
                Some(Value::Bytes(b"longrope")) => {
                    optional("rope_factors_long.weight", rot / 2)?;
                    optional("rope_factors_short.weight", rot / 2)?;
                }
                Some(Value::Bytes(_)) | None => optional("rope_freqs.weight", rot / 2)?,
                _ => return Err(invalid(&key("rope.scaling.type"))),
            }
        }
    }
    if gpt || arch == Arch::QWEN2 {
        optional("output.bias", vocab)?;
    }
    for i in 0..layers as usize {
        let heads = positive("attention.head_count", Some(i), None)?;
        let kv = positive("attention.head_count_kv", Some(i), Some(heads))?;
        if heads % kv != 0 {
            return Err(invalid(&key("attention.head_count_kv")));
        }
        let ff = positive("feed_forward_length", Some(i), None)?;
        // mirrors: src/llama-hparams.cpp::set_swa_pattern
        let local = if window == 0 {
            false
        } else {
            let field = "attention.sliding_window_pattern";
            match meta.get(key(field).as_str()) {
                Some(Value::Array(..)) => number(field, Some(i), None)? != 0,
                _ => {
                    let period = number(
                        field,
                        None,
                        Some(match arch {
                            GEMMA2 => 2,
                            OLMO2 => 4,
                            _ => 6,
                        }),
                    )?;
                    period == 0 || (i as u64 + 1) % period != 0
                }
            }
        };
        let rotary = !(gpt || arch == SMOLLM3 && i % 4 == 3);
        resolved.push(DenseLayer {
            heads,
            kv_heads: kv,
            feed_forward: ff,
            window: local.then_some(window),
            rope_base: rotary.then_some(if local { local_base } else { base }),
        });
        let fixed = matches!(arch, GPT2 | QWEN2 | OLMO | OLMO2 | INTERNLM2);
        let q = if fixed { d } else { width * heads };
        let k = if fixed || arch == QWEN3 { value } else { width } * kv;
        let v = value * kv;
        let name = |s: &str| format!("blk.{i}.{s}.weight");
        let weight = |s: &str, dims: &[u64]| check(&name(s), dims);
        if pre_norm {
            weight("attn_norm", &[d])?;
        }
        let bias = |s: &str, n: u64| {
            let b = format!("blk.{i}.{s}.bias");
            if gpt {
                check(&b, &[n])
            } else {
                optional(&b, n)
            }
        };
        if gpt || tensors.contains_key(name("attn_qkv").as_str()) {
            let total = q
                .checked_add(k)
                .and_then(|x| x.checked_add(v))
                .ok_or_else(|| invalid("QKV width"))?;
            weight("attn_qkv", &[d, total])?;
            bias("attn_qkv", total)?;
        } else {
            weight("attn_q", &[d, q])?;
            weight("attn_k", &[d, k])?;
            weight("attn_v", &[d, v])?;
        }
        if !gpt {
            for (s, n) in [("attn_q", q), ("attn_k", k), ("attn_v", v)] {
                bias(s, n)?;
            }
        } else {
            bias("attn_norm", d)?;
            bias("ffn_norm", d)?;
        }
        if gpt || llama_style {
            bias("attn_output", d)?;
            bias("ffn_down", d)?;
            bias("ffn_up", ff)?;
        }
        if llama_style {
            bias("ffn_gate", ff)?;
        }
        weight("attn_output", &[q, d])?;
        if matches!(arch, QWEN3 | GEMMA3 | GEMMA_EMBEDDING) {
            weight("attn_k_norm", &[width])?;
            weight("attn_q_norm", &[width])?;
        }
        if arch == OLMO2 {
            weight("attn_q_norm", &[d])?;
            weight("attn_k_norm", &[kv * (d / heads)])?;
        }
        if post_norm {
            weight("post_attention_norm", &[d])?;
            weight("post_ffw_norm", &[d])?;
        }
        if pre_norm {
            weight("ffn_norm", &[d])?;
        }
        if arch == MISTRAL3 {
            if let Some(dims) = tensors.get(name("ffn_norm_ada_down").as_str()) {
                let hidden = *dims
                    .get(1)
                    .ok_or_else(|| invalid(&name("ffn_norm_ada_down")))?;
                weight("ffn_norm_ada_down", &[d, hidden])?;
                weight("ffn_norm_ada_up", &[hidden, d])?;
            }
        }
        if !gpt {
            weight("ffn_gate", &[d, ff])?;
        }
        weight("ffn_up", &[d, ff])?;
        weight("ffn_down", &[ff, d])?;
    }
    Ok(resolved)
}
