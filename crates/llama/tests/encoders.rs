use gguf::{Tensor, Value};
use std::io::Result;
use vexa_llama_rs::{Arch, Arch::*, Model};
use vexa_llama_rs::{BatchExt, Context, ContextParams, Pooling};
fn encoder(arch: Arch, omit: &str) -> Result<Vec<u8>> {
    let mut m = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    m.metadata.retain(|(k, _)| k.starts_with("tokenizer."));
    m.tensors.clear();
    m.metadata
        .push(("general.architecture", Value::Bytes(arch.name().as_bytes())));
    m.metadata
        .push(("tokenizer.ggml.token_type_count", Value::U32(2)));
    let n = if arch == NOMIC_BERT_MOE { 2 } else { 1 };
    let rms = matches!(arch, EUROBERT | NEO_BERT);
    let classic = !rms && arch != MODERN_BERT;
    let fields = [
        ("block_count", Value::U32(n)),
        ("embedding_length", Value::U32(8)),
        ("feed_forward_length", Value::U32(12)),
        ("context_length", Value::U32(16)),
        ("attention.head_count", Value::U32(2)),
        ("expert_count", Value::U32(if n == 2 { 4 } else { 0 })),
        ("moe_every_n_layers", Value::U32(2)),
        ("expert_used_count", Value::U32(if n == 2 { 2 } else { 0 })),
        (
            if rms {
                "attention.layer_norm_rms_epsilon"
            } else {
                "attention.layer_norm_epsilon"
            },
            Value::F32(1e-5),
        ),
    ];
    let keys: Vec<_> = fields
        .iter()
        .map(|(k, _)| format!("{}.{k}", arch.name()))
        .collect();
    for (key, (_, value)) in keys.iter().zip(fields) {
        m.metadata.push((key, value))
    }
    let mut weights = vec![("token_embd.weight".to_string(), vec![8, 128])];
    if !rms {
        weights.push(("token_embd_norm.weight".into(), vec![8]))
    }
    if classic {
        weights.push(("token_embd_norm.bias".into(), vec![8]));
        weights.push(("token_types.weight".into(), vec![8, 2]));
    } else {
        weights.push((
            if arch == NEO_BERT {
                "enc.output_norm.weight"
            } else {
                "output_norm.weight"
            }
            .into(),
            vec![8],
        ));
    }
    if arch == BERT {
        weights.push(("position_embd.weight".into(), vec![8, 16]))
    }
    for i in 0..n {
        let mut add = |s: &str, dims: &[u64]| weights.push((format!("blk.{i}.{s}"), dims.to_vec()));
        add("attn_qkv.weight", &[8, 24]);
        add("attn_output.weight", &[8, 8]);
        if classic {
            for s in [
                "attn_output_norm.weight",
                "attn_output_norm.bias",
                "layer_output_norm.weight",
                "layer_output_norm.bias",
            ] {
                add(s, &[8])
            }
        } else {
            if arch != MODERN_BERT {
                add("attn_norm.weight", &[8])
            }
            add("ffn_norm.weight", &[8])
        }
        if arch == JINA_BERT_V2 {
            add("attn_output.bias", &[8]);
            add("ffn_down.bias", &[8])
        }
        if i == 1 {
            add("ffn_gate_inp.weight", &[8, 4]);
            add("ffn_up_exps.weight", &[8, 12, 4]);
            add("ffn_down_exps.weight", &[12, 8, 4]);
        } else {
            add(
                "ffn_up.weight",
                &[
                    8,
                    if matches!(arch, JINA_BERT_V2 | NEO_BERT | MODERN_BERT) {
                        24
                    } else {
                        12
                    },
                ],
            );
            add("ffn_down.weight", &[12, 8]);
            if matches!(arch, NOMIC_BERT | EUROBERT) {
                add("ffn_gate.weight", &[8, 12])
            }
        }
    }
    weights.push(("cls.output.weight".into(), vec![8, 1]));
    let mut seed = 123u32;
    let bytes: Vec<Vec<u8>> = weights
        .iter()
        .map(|(name, dims)| {
            (0..dims.iter().product::<u64>())
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = (seed as f32 / u32::MAX as f32 - 0.5) * 0.7;
                    (if name.contains("norm.weight") {
                        1. + v
                    } else {
                        v
                    })
                    .to_le_bytes()
                })
                .collect()
        })
        .collect();
    for ((name, dims), data) in weights.iter().zip(&bytes) {
        if name != omit {
            m.tensors.push(Tensor {
                name,
                dims: dims.clone(),
                dtype: 0,
                data,
            })
        }
    }
    m.encode()
}
#[test]
fn encoder_layouts() -> Result<()> {
    for (arch, name) in [
        (BERT, "position_embd.weight"),
        (JINA_BERT_V2, "token_types.weight"),
        (JINA_BERT_V3, "blk.0.layer_output_norm.bias"),
        (NOMIC_BERT, "blk.0.ffn_gate.weight"),
        (NOMIC_BERT_MOE, "blk.1.ffn_up_exps.weight"),
        (MODERN_BERT, "blk.0.attn_qkv.weight"),
        (NEO_BERT, "enc.output_norm.weight"),
        (EUROBERT, "blk.0.ffn_gate.weight"),
    ] {
        let data = encoder(arch, "")?;
        let m = Model::load_from_reader(data.as_slice(), Default::default())?;
        let mut c = Context::new(
            &m,
            ContextParams {
                pooling: Pooling::Rank,
                n_seq_max: 2,
                ..Default::default()
            },
        )?;
        let mut batch = BatchExt::prompt(&[1, 2], 0);
        batch.rows[0].output = true;
        batch.rows[0].sequences.push(1);
        batch.push(3, 1, false);
        c.process(&batch)?;
        let a = c.embedding(0).unwrap().to_vec();
        assert_eq!(a.len(), 8);
        assert_ne!(a, c.embedding(1).unwrap(), "{arch:?}");
        assert_eq!(c.embedding_seq(0).unwrap().len(), 1);
        assert!(c.logits(0).is_none());
        c.encode(&BatchExt {
            rows: batch.rows[..2].to_vec(),
        })?;
        assert_eq!(c.embedding(0).unwrap(), a);
        let bad = encoder(arch, name)?;
        let err = Model::load_from_reader(bad.as_slice(), Default::default())
            .err()
            .unwrap();
        assert_eq!(err.to_string(), format!("missing tensor {name}"));
    }
    Ok(())
}
