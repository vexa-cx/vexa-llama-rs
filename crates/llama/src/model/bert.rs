//! Encoder layouts from src/models/*bert*.cpp. Shapes use GGML order.
use super::{Arch, HashMap, Result, Value, invalid, io};
use Arch::*;

pub(crate) fn supports(arch: Arch) -> bool {
    matches!(
        arch,
        BERT | JINA_BERT_V2
            | JINA_BERT_V3
            | NOMIC_BERT
            | NOMIC_BERT_MOE
            | MODERN_BERT
            | NEO_BERT
            | EUROBERT
    )
}

// mirrors: src/models/bert.cpp::load_arch_tensors and sibling encoders
pub(super) fn validate(file: &gguf::Model<'_>, arch: Arch, vocab: usize) -> Result<()> {
    let meta: HashMap<_, _> = file.metadata.iter().map(|(k, v)| (*k, v)).collect();
    let tensors: HashMap<_, _> = file
        .tensors
        .iter()
        .map(|t| (t.name, t.dims.as_slice()))
        .collect();
    let key = |s: &str| format!("{}.{s}", arch.name());
    let field = |s: &str| meta.get(key(s).as_str()).copied();
    let uint = |s: &str, default: Option<u64>| match field(s) {
        Some(Value::U32(n)) => Ok(u64::from(*n)),
        None if default.is_some() => Ok(default.unwrap_or_default()),
        _ => Err(invalid(&key(s))),
    };
    let required =
        |s: &str| uint(s, None).and_then(|v| if v > 0 { Ok(v) } else { Err(invalid(&key(s))) });
    let d = required("embedding_length")?;
    let ctx = required("context_length")?;
    let layers = required("block_count")?;
    let per_layer = |name: &str, i: u64, default: Option<u64>| {
        let value = match field(name) {
            Some(Value::Array(_, v)) if v.len() as u64 == layers => match v.get(i as usize) {
                Some(Value::U32(n)) => u64::from(*n),
                Some(Value::I32(n)) if *n > 0 => *n as u64,
                _ => return Err(invalid(&key(name))),
            },
            _ => uint(name, default)?,
        };
        if value == 0 {
            Err(invalid(&key(name)))
        } else {
            Ok(value)
        }
    };
    let modern = arch == MODERN_BERT;
    let jina = arch == JINA_BERT_V2;
    let classic = !matches!(arch, MODERN_BERT | NEO_BERT | EUROBERT);
    let eps = if !classic && !modern {
        "attention.layer_norm_rms_epsilon"
    } else {
        "attention.layer_norm_epsilon"
    };
    if !matches!(field(eps),Some(Value::F32(f)) if f.is_finite()&&*f>0.) {
        return Err(invalid(&key(eps)));
    }
    let decision = if modern {
        uint("decision.block_count", Some(0))?
    } else {
        0
    };
    if decision >= layers {
        return Err(invalid(&key("decision.block_count")));
    }
    let types = match meta.get("tokenizer.ggml.token_type_count") {
        Some(Value::U32(n)) => u64::from(*n),
        None => 0,
        _ => return Err(invalid("tokenizer.ggml.token_type_count")),
    };
    if (classic && types == 0) || (decision > 0 && types != 3) {
        return Err(invalid("tokenizer.ggml.token_type_count"));
    }
    let check = |name: &str, dims: &[u64], required: bool| match tensors.get(name) {
        Some(&shape) if shape == dims => Ok(()),
        Some(shape) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected {dims:?}, got {shape:?}"),
        )),
        None if required => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing tensor {name}"),
        )),
        None => Ok(()),
    };
    check("token_embd.weight", &[d, vocab as u64], true)?;
    if classic || modern {
        check("token_embd_norm.weight", &[d], true)?;
        check("token_embd_norm.bias", &[d], classic)?;
        check("token_types.weight", &[d, types], jina || decision > 0)?;
    }
    if !classic {
        check(
            if arch == NEO_BERT {
                "enc.output_norm.weight"
            } else {
                "output_norm.weight"
            },
            &[d],
            true,
        )?;
    }
    if arch == BERT {
        check("position_embd.weight", &[d, ctx], true)?;
        let out = uint("embedding_length_out", Some(d))?;
        let out = if out == 0 { d } else { out };
        check("dense_2.weight", &[d, out], out != d)?;
    }
    let labels = match field("classifier.output_labels") {
        Some(Value::Array(8, labels)) => labels.len() as u64,
        None => 1,
        _ => return Err(invalid(&key("classifier.output_labels"))),
    };
    for (name, dims) in [
        ("cls.weight", vec![d, d]),
        ("cls.bias", vec![d]),
        ("cls.output.weight", vec![d, labels]),
        ("cls.output.bias", vec![labels]),
        ("cls.norm.weight", vec![d]),
        ("cls.norm.bias", vec![d]),
    ] {
        check(name, &dims, decision > 0)?;
    }
    let stride = if arch == NOMIC_BERT_MOE {
        uint("moe_every_n_layers", Some(0))?
    } else {
        0
    };
    for i in 0..layers {
        let heads = per_layer("attention.head_count", i, None)?;
        let kv = per_layer("attention.head_count_kv", i, Some(heads))?;
        if heads % kv != 0 || d % heads != 0 {
            return Err(invalid(&key("attention.head_count")));
        }
        let gqa = kv * uint("attention.value_length", Some(d / heads))?;
        let ff = per_layer("feed_forward_length", i, None)?;
        let tail = i >= layers - decision;
        let name = |s: &str| format!("blk.{i}.{s}.weight");
        let weight = |s: &str, shape: &[u64], required| check(&name(s), shape, required);
        let bias = |s: &str, len, required| check(&format!("blk.{i}.{s}.bias"), &[len], required);
        if modern || arch == NEO_BERT || tensors.contains_key(name("attn_qkv").as_str()) {
            let total = if modern {
                3 * d
            } else {
                gqa.checked_mul(2)
                    .and_then(|x| x.checked_add(d))
                    .ok_or_else(|| invalid("QKV width"))?
            };
            weight("attn_qkv", &[d, total], true)?;
            bias("attn_qkv", total, tail)?;
        } else {
            for (s, n) in [("attn_q", d), ("attn_k", gqa), ("attn_v", gqa)] {
                weight(s, &[d, n], true)?;
                bias(s, n, false)?;
            }
        }
        weight("attn_output", &[d, d], true)?;
        bias("attn_output", d, jina || tail)?;
        if classic {
            for norm in ["attn_output_norm", "layer_output_norm"] {
                weight(norm, &[d], true)?;
                bias(norm, d, true)?;
            }
        } else {
            weight("attn_norm", &[d], !modern || i > 0)?;
            weight("ffn_norm", &[d], true)?;
            bias("attn_norm", d, tail)?;
            bias("ffn_norm", d, tail)?;
        }
        if jina {
            for norm in ["attn_q_norm", "attn_k_norm", "attn_norm_2"] {
                weight(norm, &[d], false)?;
                bias(norm, d, false)?;
            }
        }
        if stride > 0 && i % stride == 1 {
            let experts = required("expert_count")?;
            weight("ffn_gate_inp", &[d, experts], true)?;
            weight("ffn_up_exps", &[d, ff, experts], true)?;
            weight("ffn_down_exps", &[ff, d, experts], true)?;
        } else {
            let doubled = arch == NEO_BERT
                || (modern && !tail)
                || (jina
                    && tensors
                        .get(name("ffn_up").as_str())
                        .is_some_and(|s| s.get(1) == Some(&(2 * ff))));
            let up = if doubled { 2 * ff } else { ff };
            weight("ffn_up", &[d, up], true)?;
            weight("ffn_down", &[ff, d], true)?;
            weight("ffn_gate", &[d, ff], matches!(arch, NOMIC_BERT | EUROBERT))?;
            bias("ffn_up", up, tail)?;
            bias("ffn_down", d, tail || jina)?;
        }
    }
    Ok(())
}
