use gguf::{Tensor, Value};
use std::io::Result;
use vexa_llama_rs::{Arch, Arch::*, Model, ModelParams};

// Construct independent 16-wide, two-head GGUFs with one shared KV head.
fn fixture(arch: Arch, layers: u32, extra: Vec<(&str, Value<'_>)>, omit: &str) -> Result<Model> {
    let mut m = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    m.metadata.retain(|(k, _)| k.starts_with("tokenizer."));
    m.tensors.clear();
    let mut fields = vec![
        ("block_count", Value::U32(layers)),
        ("embedding_length", Value::U32(16)),
        ("feed_forward_length", Value::U32(40)),
        ("context_length", Value::U32(128)),
        ("attention.head_count", Value::U32(2)),
        (
            "attention.head_count_kv",
            Value::U32(
                if matches!(arch, COGVLM | OLMOE | DEEPSEEK2OCR | MINICPM3 | PLM) {
                    2
                } else {
                    1
                },
            ),
        ),
        (
            if matches!(
                arch,
                OLMO | NEMOTRON_H
                    | NEMOTRON_H_MOE
                    | PHI2
                    | COMMAND_R
                    | COHERE2
                    | GPT2
                    | DBRX
                    | RWKV6
                    | RWKV7
                    | GPTNEOX
                    | MPT
                    | FALCON
                    | BLOOM
                    | STARCODER
                    | STARCODER2
                    | CODESHELL
                    | ORION
                    | JAIS2
                    | JAIS
                    | NEMOTRON
                    | STABLELM
            ) {
                "attention.layer_norm_epsilon"
            } else {
                "attention.layer_norm_rms_epsilon"
            },
            Value::F32(1e-5),
        ),
        (
            "rope.freq_base",
            Value::F32(if arch == DEEPSEEK2OCR { 10000. } else { 50000. }),
        ),
    ];
    if matches!(arch, JAMBA | GRANITE_HYBRID | LFM2 | LFM2MOE | LFM3) {
        fields.retain(|(n, _)| *n != "attention.head_count_kv");
    }
    if arch == QWEN {
        fields.retain(|(n, _)| *n != "attention.head_count_kv");
    }
    if matches!(arch, NEMOTRON_H | NEMOTRON_H_MOE) {
        fields.retain(|(n, _)| !matches!(*n, "attention.head_count_kv" | "feed_forward_length"));
        fields.push((
            "attention.head_count_kv",
            Value::Array(4, [0, 0, 1, 0].into_iter().map(Value::U32).collect()),
        ));
        fields.push((
            "feed_forward_length",
            Value::Array(4, [0, 40, 0, 40].into_iter().map(Value::U32).collect()),
        ));
    }
    if matches!(arch, KIMI_LINEAR | BAILINGMOE3) {
        fields.retain(|(n, _)| *n != "attention.head_count_kv");
        fields.push((
            "attention.head_count_kv",
            Value::Array(4, (0..layers).map(|i| Value::U32(2 * (i % 2))).collect()),
        ));
    }
    if arch == SPARK2_5 {
        fields.retain(|(n, _)| *n != "attention.head_count");
        fields.push((
            "attention.head_count",
            Value::Array(4, [2, 3, 2, 3].into_iter().map(Value::U32).collect()),
        ));
        fields.push(("attention.key_length", Value::U32(8)));
        fields.push(("attention.value_length", Value::U32(8)));
    }
    if extra.iter().any(|(key, _)| *key == "context_length") {
        fields.retain(|(key, _)| *key != "context_length");
    }
    fields.extend(extra);
    let keys: Vec<_> = fields
        .iter()
        .map(|(k, _)| {
            if k.starts_with("xielu.") {
                k.to_string()
            } else {
                format!("{}.{k}", arch.name())
            }
        })
        .collect();
    m.metadata
        .push(("general.architecture", Value::Bytes(arch.name().as_bytes())));
    for (key, (_, v)) in keys.iter().zip(fields) {
        if !key.ends_with(omit) {
            m.metadata.push((key, v))
        }
    }
    let mut weights = vec![("token_embd.weight".to_owned(), vec![16, 128])];
    if matches!(arch, LLADA_MOE | MOSHI) {
        weights.push(("output.weight".into(), vec![16, 128]));
    }
    if arch == LFM3 {
        weights.push(("rope_freqs.weight".into(), vec![4]));
    }
    if matches!(arch, LFM2 | LFM2MOE) {
        weights.push(("token_embd_norm.weight".into(), vec![16]));
    } else if !matches!(arch, OLMO | TALKIE) {
        weights.push(("output_norm.weight".into(), vec![16]))
    }
    if matches!(
        arch,
        BAILINGMOE
            | EXAONE_MOE
            | STEP35
            | MIMO2
            | MAPLE
            | ERGO
            | MAION_CODER
            | BIENENELFE1
            | KOLIBRI1
            | MELLUM
            | LAGUNA
            | FLINT
            | AFMOE
            | MINIMAX_M3
            | DOTS1
            | BAILINGMOE2
            | KIMI_LINEAR
            | BAILINGMOE3
            | APERTUS
            | XVERSE
            | PHIMOE
            | MINIMAX_M2
            | OPENAI_MOE
            | OLMOE
            | PLAMO
            | OLMO2
            | TALKIE
            | INTERNLM2
            | QWEN2MOE
            | DBRX
    ) {
        weights.push(("output.weight".into(), vec![16, 128]))
    }
    if arch == PHIMOE {
        weights.push(("output_norm.bias".into(), vec![16]));
        weights.push(("output.bias".into(), vec![128]));
    }
    if arch == GEMMA4 {
        weights.push(("per_layer_token_embd.weight".into(), vec![16, 128]));
        weights.push(("per_layer_model_proj.weight".into(), vec![16, 16]));
        weights.push(("per_layer_proj_norm.weight".into(), vec![4]));
    }
    if arch == STARCODER {
        weights.push(("position_embd.weight".into(), vec![16, 128]))
    }
    if arch == BLOOM {
        weights.push(("token_embd_norm.weight".into(), vec![16]));
        weights.push(("token_embd_norm.bias".into(), vec![16]))
    }
    if arch == QWEN {
        weights.push(("output.weight".into(), vec![16, 128]))
    }
    if matches!(
        arch,
        GPTNEOX
            | FALCON
            | MPT
            | STARCODER
            | STARCODER2
            | CODESHELL
            | ORION
            | JAIS2
            | JAIS
            | NEMOTRON
            | BLOOM
            | STABLELM
    ) {
        weights.push(("output.weight".into(), vec![16, 128]));
        if arch != MPT {
            weights.push(("output_norm.bias".into(), vec![16]))
        }
    }
    if matches!(arch, GPT2 | PHI2) {
        weights.push(("output_norm.bias".into(), vec![16]));
        if arch == GPT2 {
            weights.push(("position_embd.weight".into(), vec![16, 128]))
        } else {
            weights.push(("output.weight".into(), vec![16, 128]));
            weights.push(("output.bias".into(), vec![128]))
        }
    }
    if matches!(arch, RWKV6QWEN2 | ARWKV7) {
        weights.push(("output.weight".into(), vec![16, 128]));
    }
    if matches!(arch, RWKV6 | RWKV7) {
        for n in [
            "token_embd_norm.weight",
            "token_embd_norm.bias",
            "output_norm.bias",
        ] {
            weights.push((n.into(), vec![16]))
        }
        weights.push(("output.weight".into(), vec![16, 128]));
    }
    for i in 0..layers {
        if arch == GRANITE_SWITCH {
            for (name, src, dst) in [
                ("attn_q", 16, 16),
                ("attn_k", 16, 8),
                ("attn_v", 16, 8),
                ("attn_output", 16, 16),
                ("ffn_up", 16, 40),
                ("ffn_gate", 16, 40),
                ("ffn_down", 40, 16),
            ] {
                weights.push((format!("blk.{i}.{name}.lora_a"), vec![src, 2, 3]));
                weights.push((format!("blk.{i}.{name}.lora_b"), vec![2, dst, 3]));
            }
        }
        let mut add = |name: &str, dims: &[u64]| {
            weights.push((format!("blk.{i}.{name}.weight"), dims.to_vec()))
        };
        if arch == PLAMO3 {
            for key in ["attn_norm", "ffn_norm"] {
                add(key, &[16]);
            }
            for key in ["attn_q_norm", "attn_k_norm"] {
                add(key, &[8]);
            }
            add("attn_qkv", &[16, 30]);
            add("attn_output", &[12, 16]);
            add("ffn_up", &[16, 80]);
            add("ffn_down", &[40, 16]);
            for key in ["post_attention_norm", "post_ffw_norm"] {
                weights.push((format!("blk.{i}.{key}"), vec![16]));
            }
            continue;
        }
        if matches!(arch, RWKV6QWEN2 | ARWKV7 | RWKV6 | RWKV7) {
            let hybrid = matches!(arch, RWKV6QWEN2 | ARWKV7);
            add("attn_norm", &[16]);
            if hybrid {
                add("ffn_norm", &[16]);
                add("ffn_gate", &[16, 40]);
                add("ffn_up", &[16, 40]);
                add("ffn_down", &[40, 16]);
            } else {
                add("attn_norm_2", &[16]);
                add("time_mix_ln", &[16]);
                add("channel_mix_lerp_k", &[16, 1, 1]);
                add("channel_mix_key", &[16, 40]);
                add("channel_mix_value", &[40, 16]);
            }
            for name in ["time_mix_key", "time_mix_value"] {
                add(name, &[16, if arch == RWKV6QWEN2 { 4 } else { 16 }]);
            }
            add("time_mix_receptance", &[16, 16]);
            add("time_mix_output", &[16, 16]);
            if matches!(arch, RWKV6 | RWKV6QWEN2) {
                add("time_mix_w1", &[16, 15]);
                add("time_mix_w2", &[3, 16, 5]);
                add("time_mix_lerp_x", &[16, 1, 1]);
                add("time_mix_lerp_fused", &[16, 1, 1, 5]);
                if !hybrid {
                    add("time_mix_first", &[4, 4]);
                }
                add("time_mix_decay", &[16]);
                add("time_mix_decay_w1", &[16, 3]);
                add("time_mix_decay_w2", &[3, 16]);
                add("time_mix_gate", &[16, 16]);
                if hybrid {
                    continue;
                }
                add("channel_mix_lerp_r", &[16, 1, 1]);
                add("channel_mix_receptance", &[16, 16]);
            } else {
                add("time_mix_lerp_fused", &[16, 1, 1, 6]);
                for n in [
                    "time_mix_w0",
                    "time_mix_a0",
                    "time_mix_v0",
                    "time_mix_r_k",
                    "time_mix_k_a",
                    "time_mix_k_k",
                ] {
                    add(n, &[16])
                }
                for n in ["w", "a", "v", "g"] {
                    add(&format!("time_mix_{n}1"), &[16, 3]);
                    add(&format!("time_mix_{n}2"), &[3, 16]);
                }
            }
            if hybrid {
                continue;
            }
            for n in ["attn_norm", "attn_norm_2", "time_mix_ln"] {
                weights.push((format!("blk.{i}.{n}.bias"), vec![16]))
            }
            continue;
        }
        if matches!(arch, LFM2 | LFM2MOE | LFM3) {
            add("attn_norm", &[16]);
            add("ffn_norm", &[16]);
            if arch == LFM3 && i < 2 {
                add("post_attention_norm", &[16]);
                add("post_ffw_norm", &[16]);
            }
            if i % 2 == 0 {
                add("shortconv.conv", &[3, 16]);
                add("shortconv.in_proj", &[16, 48]);
                add("shortconv.out_proj", &[16, 16]);
            } else {
                add("attn_qkv", &[16, 32]);
                add("attn_output", &[16, 16]);
                add("attn_q_norm", &[8]);
                add("attn_k_norm", &[8]);
                if arch == LFM3 {
                    add("attn_gate", &[16, 2]);
                }
            }
            if arch == LFM2MOE && i > 0 {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_gate_exps", &[16, 20, 4]);
                add("ffn_up_exps", &[16, 20, 4]);
                add("ffn_down_exps", &[20, 16, 4]);
                weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
            } else {
                add("ffn_up", &[16, 40]);
                add("ffn_gate", &[16, 40]);
                add("ffn_down", &[40, 16]);
            }
            continue;
        }
        if matches!(
            arch,
            MAMBA | MAMBA2 | JAMBA | GRANITE_HYBRID | NEMOTRON_H | NEMOTRON_H_MOE | FALCON_H1
        ) {
            add("attn_norm", &[16]);
            if arch == FALCON_H1 {
                add("attn_qkv", &[16, 32]);
                add("attn_output", &[16, 16]);
                add("ffn_up", &[16, 40]);
                add("ffn_gate", &[16, 40]);
                add("ffn_down", &[40, 16]);
            }
            if arch == NEMOTRON_H_MOE && i % 2 == 1 {
                let count = if i == 1 { 4 } else { 3 };
                add("ffn_gate_inp", &[16, count]);
                add("ffn_latent_down", &[16, 8]);
                add("ffn_latent_up", &[8, 16]);
                add("ffn_up_exps", &[8, 20, count]);
                add("ffn_down_exps", &[20, 8, count]);
                add("ffn_up_shexp", &[16, 12]);
                add("ffn_down_shexp", &[12, 16]);
                weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![count]));
                continue;
            }
            if matches!(arch, NEMOTRON_H | NEMOTRON_H_MOE) && i != 0 {
                if i == 2 {
                    add("attn_qkv", &[16, 32]);
                    add("attn_output", &[16, 16]);
                } else {
                    add("ffn_up", &[16, 40]);
                    add("ffn_down", &[40, 16]);
                }
                continue;
            }
            if matches!(arch, JAMBA | GRANITE_HYBRID) {
                add("ffn_norm", &[16]);
                add("ffn_up", &[16, 40]);
                add("ffn_gate", &[16, 40]);
                add("ffn_down", &[40, 16]);
                if i % 2 == 1 {
                    add("attn_qkv", &[16, 32]);
                    add("attn_output", &[16, 16]);
                    continue;
                }
                if arch == JAMBA {
                    add("ssm_dt_norm", &[4]);
                    add("ssm_b_norm", &[6]);
                    add("ssm_c_norm", &[6]);
                }
            }
            let second = matches!(
                arch,
                MAMBA2 | GRANITE_HYBRID | NEMOTRON_H | NEMOTRON_H_MOE | FALCON_H1
            );
            let channels = if second { 56 } else { 32 };
            add("ssm_in", &[16, if second { 92 } else { 64 }]);
            add("ssm_conv1d", &[3, channels]);
            add("ssm_out", &[32, 16]);
            if second {
                if arch != FALCON_H1 || i % 2 == 0 {
                    add("ssm_norm", &[16, 2]);
                }
            } else {
                add("ssm_x", &[32, 16]);
                add("ssm_dt", &[4, 32]);
            }
            if arch == FALCON_H1 {
                weights.push((format!("blk.{i}.ffn_norm"), vec![16]));
            }
            for (n, shape) in [
                ("conv1d.bias", vec![channels]),
                ("dt.bias", vec![if second { 4 } else { 32 }]),
                ("a", if second { vec![1, 4] } else { vec![6, 32] }),
                ("d", if second { vec![1, 4] } else { vec![32] }),
            ] {
                weights.push((format!("blk.{i}.ssm_{n}"), shape))
            }
            continue;
        }
        if matches!(arch, QWEN2MOE | GROK | DBRX | PHIMOE | OLMOE) {
            add("attn_norm", &[16]);
            if arch == OLMOE {
                add("attn_qkv", &[16, 48]);
                add("attn_q_norm", &[16]);
                add("attn_k_norm", &[16]);
            } else {
                add("attn_qkv", &[16, 32]);
            }
            add("attn_output", &[16, 16]);
            if arch != DBRX {
                add("ffn_norm", &[16])
            }
            if matches!(arch, DBRX | GROK) {
                add("attn_output_norm", &[16])
            }
            if arch == GROK {
                add("layer_output_norm", &[16])
            }
            let size = if arch == QWEN2MOE { 20 } else { 40 };
            add("ffn_gate_inp", &[16, 4]);
            add("ffn_gate_exps", &[16, size, 4]);
            add("ffn_up_exps", &[16, size, 4]);
            add("ffn_down_exps", &[size, 16, 4]);
            if arch == QWEN2MOE {
                add("ffn_gate_inp_shexp", &[16]);
                add("ffn_gate_shexp", &[16, 40]);
                add("ffn_up_shexp", &[16, 40]);
                add("ffn_down_shexp", &[40, 16]);
            }
            if arch == PHIMOE {
                for name in ["attn_norm", "ffn_norm", "attn_output"] {
                    weights.push((format!("blk.{i}.{name}.bias"), vec![16]));
                }
            }
            continue;
        }
        if matches!(arch, MINICPM3 | PLM) {
            add("attn_norm", &[16]);
            if arch == PLM {
                add("attn_q", &[16, 16]);
            } else {
                add("attn_q_a", &[16, 6]);
                add("attn_q_a_norm", &[6]);
                add("attn_q_b", &[6, 16]);
            }
            add("attn_kv_a_mqa", &[16, 10]);
            add("attn_kv_a_norm", &[6]);
            add("attn_kv_b", &[6, 18]);
            add("attn_output", &[10, 16]);
            add("ffn_norm", &[16]);
            if arch == MINICPM3 {
                add("ffn_gate", &[16, 40]);
            }
            add("ffn_up", &[16, 40]);
            add("ffn_down", &[40, 16]);
            continue;
        }
        if matches!(
            arch,
            KIMI_LINEAR | BAILINGMOE3 | MISTRAL4 | DEEPSEEK2 | DEEPSEEK32 | GLM_DSA
        ) {
            for n in ["attn_norm", "ffn_norm"] {
                add(n, &[16])
            }
            let hybrid = matches!(arch, KIMI_LINEAR | BAILINGMOE3);
            let recurrent = hybrid && i % 2 == 0;
            if recurrent {
                for k in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                    add(k, &[16, 16]);
                }
                for k in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    add(k, &[3, 1, 16, 1]);
                }
                for k in ["ssm_f_a", "ssm_g_a"] {
                    add(k, &[16, if arch == KIMI_LINEAR { 8 } else { 16 }]);
                }
                if arch == KIMI_LINEAR {
                    add("ssm_f_b", &[8, 16]);
                    add("ssm_g_b", &[8, 16]);
                }
                add("ssm_beta", &[16, 2]);
                add("ssm_norm", &[8]);
            } else {
                if arch == BAILINGMOE3 {
                    add("attn_gate", &[16, 2]);
                }
                if arch == KIMI_LINEAR {
                    add("attn_q", &[16, 16]);
                } else {
                    add("attn_q_a", &[16, 6]);
                    add("attn_q_a_norm", &[6]);
                    add("attn_q_b", &[6, 16]);
                }
                add("attn_kv_a_mqa", &[16, 10]);
                add("attn_kv_a_norm", &[6]);
                add("attn_k_b", &[4, 6, 2]);
                add("attn_v_b", &[6, 5, 2]);
                add("attn_output", &[10, 16]);
            }
            if i == 0 {
                add("ffn_up", &[16, 40]);
                add("ffn_gate", &[16, 40]);
                add("ffn_down", &[40, 16]);
            } else {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_gate_exps", &[16, 20, 4]);
                add("ffn_up_exps", &[16, 20, 4]);
                add("ffn_down_exps", &[20, 16, 4]);
                add("ffn_up_shexp", &[16, 20]);
                add("ffn_gate_shexp", &[16, 20]);
                add("ffn_down_shexp", &[20, 16]);
            }
            if hybrid {
                if recurrent {
                    weights.push((format!("blk.{i}.ssm_a"), vec![1, 2]));
                    weights.push((format!("blk.{i}.ssm_dt.bias"), vec![16]));
                }
                if i > 0 {
                    weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
                }
            } else if matches!(arch, DEEPSEEK32 | GLM_DSA) {
                add("indexer.attn_q_b", &[6, 16]);
                add("indexer.attn_k", &[16, 8]);
                add("indexer.k_norm", &[8]);
                add("indexer.proj", &[16, 2]);
                weights.push((format!("blk.{i}.indexer.k_norm.bias"), vec![8]));
                if arch == GLM_DSA && i > 0 {
                    weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
                }
            }
            continue;
        }
        if matches!(arch, FALCON | MPT) {
            add("attn_norm", &[16]);
            add("attn_qkv", &[16, 32]);
            add("attn_output", &[16, 16]);
            add("ffn_up", &[16, 40]);
            add("ffn_down", &[40, 16]);
            if arch == MPT {
                add("ffn_norm", &[16])
            } else {
                if i % 2 == 0 {
                    add("attn_norm_2", &[16]);
                    weights.push((format!("blk.{i}.attn_norm_2.bias"), vec![16]))
                }
                weights.push((format!("blk.{i}.attn_norm.bias"), vec![16]));
            }
            continue;
        }
        if matches!(arch, STABLELM | QWEN) {
            add("attn_norm", &[16]);
            add("attn_qkv", &[16, if arch == QWEN { 48 } else { 32 }]);
            add("attn_output", &[16, 16]);
            if arch == QWEN || i % 2 == 0 {
                add("ffn_norm", &[16])
            }
            if arch == STABLELM {
                add("attn_q_norm", &[8, 2]);
                add("attn_k_norm", &[8, 1]);
            }
            let n = if arch == QWEN { 20 } else { 40 };
            add("ffn_up", &[16, n]);
            add("ffn_gate", &[16, n]);
            add("ffn_down", &[n, 16]);
            if arch == STABLELM {
                weights.push((format!("blk.{i}.attn_norm.bias"), vec![16]));
                if i % 2 == 0 {
                    weights.push((format!("blk.{i}.ffn_norm.bias"), vec![16]));
                }
            } else {
                weights.push((format!("blk.{i}.attn_qkv.bias"), vec![48]));
            }
            continue;
        }
        if matches!(
            arch,
            JAIS | GPT2 | PHI2 | PHI3 | CHATGLM | GLM4 | GPTNEOX | STARCODER | STARCODER2 | BLOOM
        ) {
            add("attn_norm", &[16]);
            add("attn_qkv", &[16, 32]);
            add("attn_output", &[16, 16]);
            if arch != PHI2 {
                add("ffn_norm", &[16]);
            }
            add(
                "ffn_up",
                &[
                    16,
                    if matches!(arch, PHI3 | CHATGLM | GLM4) {
                        80
                    } else {
                        40
                    },
                ],
            );
            add("ffn_down", &[40, 16]);
            if arch == JAIS {
                add("ffn_gate", &[16, 40]);
            }
            if arch == GLM4 {
                add("post_attention_norm", &[16]);
                add("post_ffw_norm", &[16]);
            }
            if matches!(arch, CHATGLM | GLM4) {
                weights.push((format!("blk.{i}.attn_qkv.bias"), vec![32]));
            } else if arch != PHI3 {
                for (n, size) in [
                    ("attn_norm", 16),
                    ("attn_qkv", 32),
                    ("attn_output", 16),
                    ("ffn_up", 40),
                    ("ffn_down", 16),
                    ("ffn_norm", 16),
                ] {
                    if n != "ffn_norm"
                        || matches!(arch, JAIS | GPT2 | GPTNEOX | STARCODER | STARCODER2 | BLOOM)
                    {
                        weights.push((format!("blk.{i}.{n}.bias"), vec![size]))
                    }
                }
            }
            if arch == JAIS {
                weights.push((format!("blk.{i}.ffn_gate.bias"), vec![40]));
            }
            continue;
        }
        if matches!(arch, QWEN35 | CLOVER_MOE | QWEN35MOE | QWEN3NEXT) {
            add("attn_norm", &[16]);
            add("post_attention_norm", &[16]);
            if matches!(arch, QWEN3NEXT | CLOVER_MOE | QWEN35MOE) {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_gate_inp_shexp", &[16]);
                for name in ["ffn_gate_exps", "ffn_up_exps"] {
                    add(name, &[16, 20, 4]);
                }
                add("ffn_down_exps", &[20, 16, 4]);
                add("ffn_gate_shexp", &[16, 40]);
                add("ffn_up_shexp", &[16, 40]);
                add("ffn_down_shexp", &[40, 16]);
            } else {
                add("ffn_gate", &[16, 40]);
                add("ffn_up", &[16, 40]);
                add("ffn_down", &[40, 16]);
            }
            if i == 3 {
                add("attn_q", &[16, 32]);
                add("attn_k", &[16, 8]);
                add("attn_v", &[16, 8]);
                add("attn_q_norm", &[8]);
                add("attn_k_norm", &[8]);
                add("attn_output", &[16, 16]);
            } else {
                if arch == QWEN3NEXT {
                    add("attn_qkv", &[16, 32]);
                    add("attn_gate", &[16, 16]);
                    add("ssm_ba", &[16, 8])
                } else if i == 0 && arch == QWEN35 {
                    add("attn_qkv_gate", &[16, 48]);
                    add("ssm_beta_alpha", &[16, 8])
                } else {
                    add("attn_qkv", &[16, 32]);
                    add("attn_gate", &[16, 16]);
                    add("ssm_beta", &[16, 4]);
                    add("ssm_alpha", &[16, 4])
                }
                add("ssm_conv1d", &[3, 32]);
                add("ssm_norm", &[4]);
                add("ssm_out", &[16, 16]);
                weights.push((format!("blk.{i}.ssm_a"), vec![4]));
                weights.push((format!("blk.{i}.ssm_dt.bias"), vec![4]));
            }
            continue;
        }
        if arch == GEMMA4 {
            let h = if i % 2 == 0 { 4 } else { 8 };
            for n in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
                "post_norm",
            ] {
                add(n, &[16])
            }
            add("attn_q", &[16, 2 * h]);
            add("attn_q_norm", &[h]);
            add("attn_output", &[2 * h, 16]);
            if i < 2 {
                add("attn_k", &[16, h]);
                add("attn_k_norm", &[h]);
                if i == 0 {
                    add("attn_v", &[16, h])
                }
            }
            add("inp_gate", &[16, 4]);
            add("proj", &[4, 16]);
            add("layer_output_scale", &[1]);
            add("ffn_up", &[16, 40]);
            add("ffn_gate", &[16, 40]);
            add("ffn_down", &[40, 16]);
            if i == 3 {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_gate_exps", &[16, 20, 4]);
                add("ffn_up_exps", &[16, 20, 4]);
                add("ffn_down_exps", &[20, 16, 4]);
                for n in ["post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2"] {
                    add(n, &[16])
                }
                weights.push((format!("blk.{i}.ffn_gate_inp.scale"), vec![16]));
            }
            continue;
        }
        if arch == DOMYN_EDGE {
            let width = if i % 2 == 0 { 6 } else { 8 };
            add("attn_norm", &[16]);
            add("post_attention_norm", &[16]);
            add("attn_k_norm", &[width]);
            add("attn_q", &[16, width * 2]);
            add("attn_k", &[16, width]);
            add("attn_v", &[16, width]);
            add("attn_output", &[width * 2, 16]);
            add("ffn_norm", &[16]);
            add("post_ffw_norm", &[16]);
            add("ffn_gate", &[16, 40]);
            add("ffn_up", &[16, 40]);
            add("ffn_down", &[40, 16]);
            continue;
        }
        if matches!(arch, PLAMO | COMMAND_R | COHERE2 | COHERE2MOE) {
            add("attn_norm", &[16]);
            if arch == COMMAND_R && layers >= 64 {
                add("attn_q_norm", &[8, 2]);
                add("attn_k_norm", &[8, 1]);
            }
        } else if !matches!(arch, TALKIE | EXAONE4 | OLMO | OLMO2) {
            add("attn_norm", &[16]);
            add(
                if matches!(arch, OPENAI_MOE | SEED_OSS | GLM4_MOE) {
                    "post_attention_norm"
                } else {
                    "ffn_norm"
                },
                &[16],
            )
        }
        if arch == TALKIE {
            add("attn_q_norm", &[1, 2]);
            add("layer_output_scale", &[1]);
        }
        if arch == CHAMELEON {
            add("attn_q_norm", &[8, 2]);
            add("attn_k_norm", &[8, 1]);
        }
        if matches!(arch, GEMMA2 | GEMMA3 | EXAONE4 | GEMMA_EMBEDDING | OLMO2) {
            add("post_attention_norm", &[16]);
            add("post_ffw_norm", &[16])
        }
        if matches!(
            arch,
            GEMMA3
                | APERTUS
                | HUNYUAN_VL
                | HUNYUAN_DENSE
                | HUNYUAN_MOE
                | EXAONE4
                | GEMMA_EMBEDDING
                | EXAONE_MOE
                | LAGUNA
                | FLINT
                | AFMOE
                | MINIMAX_M3
                | DOTS1
                | BAILINGMOE2
                | OLMO2
                | QWEN3
                | MAINCODER
                | VLLM_DECISION2
                | MELLUM
                | MAPLE
                | ERGO
                | MAION_CODER
                | BIENENELFE1
                | KOLIBRI1
                | QWEN3MOE
                | LLADA_MOE
                | RND1
                | QWEN3TTS
                | QWEN3VL
                | QWEN3VLMOE
        ) {
            add("attn_q_norm", &[if arch == OLMO2 { 16 } else { 8 }]);
            add("attn_k_norm", &[8])
        }
        if arch == MISTRAL3 {
            add("ffn_norm_ada_down", &[16, 4]);
            add("ffn_norm_ada_up", &[4, 16])
        }
        if matches!(arch, OPENELM | GLM4_MOE) {
            add("attn_q_norm", &[8]);
            add("attn_k_norm", &[8]);
        }
        if arch == STEP35 && i % 2 == 0 {
            add("attn_gate", &[16, 2]);
            add("attn_q_norm", &[8]);
            add("attn_k_norm", &[8]);
        }
        if arch == COGVLM {
            add("vis_attn_qkv", &[16, 48]);
            add("vis_attn_output", &[16, 16]);
            add("vis_up", &[16, 40]);
            add("vis_gate", &[16, 40]);
            add("vis_down", &[40, 16]);
        }
        if arch == MIMO2 {
            add("attn_qkv", &[16, 30]);
            if i % 2 == 0 {
                add("attn_sinks", &[2]);
            }
        } else if matches!(arch, COGVLM | DEEPSEEK2OCR) {
            add("attn_qkv", &[16, 48])
        } else if matches!(arch, INTERNLM2 | GRANITE_SWITCH | OPENELM) {
            add("attn_qkv", &[16, 32])
        } else {
            add(
                "attn_q",
                &[
                    16,
                    if arch == SPARK2_5 && i % 2 == 1 {
                        24
                    } else {
                        16
                    },
                ],
            );
            add("attn_k", &[16, 8]);
            add("attn_v", &[16, 8]);
        }
        add(
            "attn_output",
            &[
                if arch == MIMO2 {
                    12
                } else if arch == SPARK2_5 && i % 2 == 1 {
                    24
                } else {
                    16
                },
                16,
            ],
        );
        if arch == SPARK2_5 {
            add("attn_gate", &[16, 2 + i as u64 % 2]);
        }
        if arch == ERGO {
            for key in [
                "attn_resid_scale",
                "ffn_resid_scale",
                "post_attention_norm",
                "post_ffw_norm",
            ] {
                add(key, &[16]);
            }
            if i == 0 {
                add("ffn_up", &[16, 40]);
                add("ffn_down", &[40, 16]);
            } else {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_up_exps", &[16, 20, 4]);
                add("ffn_down_exps", &[20, 16, 4]);
                add("ffn_post_exp_norm", &[16, 4]);
                add("ffn_up_shexp", &[16, 32]);
                add("ffn_down_shexp", &[32, 16]);
                add("ffn_post_shexp_norm", &[16]);
                weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
            }
            continue;
        }
        if arch == MAION_CODER {
            add("post_attention_norm", &[16]);
            add("post_ffw_norm", &[16]);
            if i % 2 == 1 {
                add("ffn_gate_inp", &[16, 4]);
                add("ffn_latent_down", &[16, 6]);
                add("ffn_latent_up", &[6, 16]);
                add("ffn_gate_exps", &[6, 20, 4]);
                add("ffn_up_exps", &[6, 20, 4]);
                add("ffn_down_exps", &[20, 6, 4]);
                continue;
            }
        }
        if matches!(arch, STEP35 | MIMO2) && i % 2 == 1 {
            add("ffn_gate_inp", &[16, 4]);
            add("ffn_gate_exps", &[16, 20, 4]);
            add("ffn_up_exps", &[16, 20, 4]);
            add("ffn_down_exps", &[20, 16, 4]);
            if arch == STEP35 {
                add("ffn_gate_shexp", &[16, 24]);
                add("ffn_up_shexp", &[16, 24]);
                add("ffn_down_shexp", &[24, 16]);
            }
            weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
            continue;
        }
        if arch == FLINT {
            add("attn_sinks", &[2]);
        }
        if arch == MINICPM5_MOE {
            add("attn_gate", &[16, 16]);
        }
        if arch == LAGUNA {
            add("attn_gate", &[16, if layers == 4 { 2 } else { 16 }]);
        }
        if arch == AFMOE {
            add("attn_gate", &[16, 16]);
            add("post_attention_norm", &[16]);
            add("post_ffw_norm", &[16]);
        }
        if arch == MINIMAX_M3 && i > 0 {
            for key in ["q", "k"] {
                add(&format!("indexer.{key}_proj"), &[16, 6]);
                add(&format!("indexer.{key}_norm"), &[6]);
            }
        }
        if arch == ARCTIC
            || matches!(arch, BAILINGMOE | HUNYUAN_MOE)
            || matches!(
                arch,
                HUNYUAN_MOE
                    | EXAONE_MOE
                    | LAGUNA
                    | FLINT
                    | COHERE2MOE
                    | MINICPM5_MOE
                    | AFMOE
                    | MINIMAX_M3
                    | DOTS1
                    | BAILINGMOE
                    | BAILINGMOE2
                    | DEEPSEEK
                    | DEEPSEEK2OCR
                    | GLM4_MOE
                    | ERNIE4_5_MOE
            ) && i > 0
        {
            let n = if matches!(arch, ARCTIC | HUNYUAN_MOE) {
                40
            } else {
                20
            };
            add("ffn_gate_inp", &[16, 4]);
            add("ffn_gate_exps", &[16, n, 4]);
            add("ffn_up_exps", &[16, n, 4]);
            add("ffn_down_exps", &[n, 16, 4]);
            if matches!(
                arch,
                HUNYUAN_MOE
                    | EXAONE_MOE
                    | LAGUNA
                    | FLINT
                    | COHERE2MOE
                    | MINICPM5_MOE
                    | AFMOE
                    | MINIMAX_M3
                    | DOTS1
                    | BAILINGMOE
                    | BAILINGMOE2
                    | DEEPSEEK
                    | DEEPSEEK2OCR
                    | GLM4_MOE
                    | ERNIE4_5_MOE
            ) {
                add("ffn_gate_shexp", &[16, 40]);
                add("ffn_up_shexp", &[16, 40]);
                add("ffn_down_shexp", &[40, 16]);
                if matches!(
                    arch,
                    LAGUNA | AFMOE | MINICPM5_MOE | MINIMAX_M3 | GLM4_MOE | ERNIE4_5_MOE
                ) {
                    weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
                }
                continue;
            }
            add("ffn_norm_exps", &[16]);
        }
        if matches!(arch, GRANITE_MOE | GRANITE_SWA) {
            add("ffn_gate_inp", &[16, 4]);
            add("ffn_gate_exps", &[16, 40, 4]);
            add("ffn_up_exps", &[16, 40, 4]);
            add("ffn_down_exps", &[40, 16, 4]);
            if arch == GRANITE_SWA {
                add("attn_sinks", &[2]);
                add("ffn_up_shexp", &[16, 24]);
            } else {
                add("ffn_gate_shexp", &[16, 12]);
                add("ffn_up_shexp", &[16, 12]);
            }
            add("ffn_down_shexp", &[12, 16]);
            continue;
        }
        if matches!(
            arch,
            OPENAI_MOE
                | MINIMAX_M2
                | SMALLTHINKER
                | MELLUM
                | LLADA_MOE
                | RND1
                | MAPLE
                | BIENENELFE1
                | KOLIBRI1
                | QWEN3MOE
                | QWEN3VLMOE
        ) || arch == LLAMA4 && i % 2 == 1
        {
            if matches!(arch, BIENENELFE1 | KOLIBRI1) {
                add("post_attention_norm", &[16]);
                add("post_ffw_norm", &[16]);
                add("ffn_gate_shexp", &[16, 32]);
                add("ffn_up_shexp", &[16, 32]);
                add("ffn_down_shexp", &[32, 16]);
            }
            if arch == LLAMA4 {
                add("ffn_gate_shexp", &[16, 20]);
                add("ffn_up_shexp", &[16, 20]);
                add("ffn_down_shexp", &[20, 16]);
            }
            add("ffn_gate_inp", &[16, 4]);
            add("ffn_gate_exps", &[16, 20, 4]);
            add("ffn_up_exps", &[16, 20, 4]);
            add("ffn_down_exps", &[20, 16, 4]);
            if matches!(arch, BIENENELFE1 | KOLIBRI1) {
                weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
            } else if arch == MINIMAX_M2 {
                add("attn_q_norm", &[16]);
                add("attn_k_norm", &[8]);
                weights.push((format!("blk.{i}.exp_probs_b.bias"), vec![4]));
            } else if arch == OPENAI_MOE {
                add("attn_sinks", &[2]);
                for (key, dims) in [
                    ("attn_output", vec![16]),
                    ("ffn_gate_inp", vec![4]),
                    ("ffn_gate_exps", vec![20, 4]),
                    ("ffn_up_exps", vec![20, 4]),
                    ("ffn_down_exps", vec![16, 4]),
                ] {
                    weights.push((format!("blk.{i}.{key}.bias"), dims));
                }
            }
            continue;
        }
        if arch == BITNET {
            add("attn_sub_norm", &[16]);
            add("ffn_sub_norm", &[40]);
        }
        if !matches!(arch, APERTUS | ARCEE | JAIS2 | NEMOTRON | CODESHELL) {
            add("ffn_gate", &[16, 40]);
        }
        add("ffn_up", &[16, 40]);
        add("ffn_down", &[40, 16]);
        if arch == PANGU_EMBED {
            weights.push((format!("blk.{i}.attn_output.bias"), vec![16]));
        }
        if matches!(arch, ORION | NEMOTRON | JAIS2 | CODESHELL) {
            for (name, size) in [
                ("attn_norm", 16),
                ("ffn_norm", 16),
                ("attn_output", 16),
                ("ffn_up", 40),
                ("ffn_down", 16),
            ] {
                if name.ends_with("norm") || matches!(arch, JAIS2 | CODESHELL) {
                    weights.push((format!("blk.{i}.{name}.bias"), vec![size]));
                }
            }
        }
    }
    if arch == VLLM_DECISION2 {
        for role in ["query", "option"] {
            for param in ["weight", "bias"] {
                weights.push((format!("decision.{role}_norm.{param}"), vec![16]));
            }
        }
        for name in ["key", "query", "option_mlp", "query_mlp"] {
            weights.push((format!("decision.{name}.weight"), vec![16, 7]));
        }
        weights.push(("decision.option_mlp.bias".into(), vec![7]));
        weights.push(("decision.scorer_out.weight".into(), vec![7, 1]));
    }
    let mut seed = 421u32;
    let data: Vec<Vec<u8>> = weights
        .iter()
        .map(|(name, dims)| {
            (0..dims.iter().product::<u64>())
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = (seed as f32 / u32::MAX as f32 - 0.5) * 0.4;
                    (if name.contains("norm") { 1. + x } else { x }).to_le_bytes()
                })
                .collect()
        })
        .collect();
    for ((name, dims), bytes) in weights.iter().zip(&data) {
        if name != omit {
            m.tensors.push(Tensor {
                name,
                dims: dims.clone(),
                dtype: 0,
                data: bytes,
            })
        }
    }
    Model::load_from_reader(
        m.encode()?.as_slice(),
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )
}
#[test]
fn dense_variants() -> Result<()> {
    for (arch, required) in [
        (GEMMA, "blk.0.ffn_gate.weight"),
        (GEMMA2, "blk.0.post_ffw_norm.weight"),
        (GEMMA3, "blk.0.attn_q_norm.weight"),
        (LLAMA_EMBED, "blk.0.ffn_gate.weight"),
        (GEMMA_EMBEDDING, "attention.sliding_window"),
        (OLMO, "attention.layer_norm_epsilon"),
        (OLMO2, "blk.0.post_attention_norm.weight"),
        (INTERNLM2, "output.weight"),
        (SMOLLM3, "blk.0.attn_output.weight"),
        (MINICPM, "blk.0.ffn_down.weight"),
        (GRANITE, "logit_scale"),
        (MISTRAL3, "blk.0.ffn_norm_ada_up.weight"),
    ] {
        let make = |omit| {
            fixture(
                arch,
                1,
                match arch {
                    GRANITE => vec![("logit_scale", Value::F32(2.))],
                    GEMMA_EMBEDDING => vec![("attention.sliding_window", Value::U32(64))],
                    _ => vec![],
                },
                omit,
            )
        };
        let model = make("-")?;
        let info = model.dense_layers()?;
        assert_eq!(
            (info[0].heads, info[0].kv_heads, info[0].feed_forward),
            (2, 1, 40)
        );
        let err = make(required)?.validate_dense().unwrap_err();
        assert!(err.to_string().contains(required), "{arch:?} {err}");
        let mut data = vec![];
        model.save(&mut data)?;
        if matches!(arch, GEMMA_EMBEDDING | LLAMA_EMBED) {
            let m = Model::load_from_reader(data.as_slice(), Default::default())?;
            let mut c = vexa_llama_rs::Context::new(&m, Default::default())?;
            let mut b = vexa_llama_rs::BatchExt::prompt(&[1, 2], 0);
            b.rows[0].output = true;
            c.encode(&b)?;
            let first = c.embedding(0).unwrap().to_vec();
            assert_eq!(first.len(), 16);
            b.rows[1].input = vexa_llama_rs::Input::Token(3);
            c.encode(&b)?;
            assert_ne!(c.embedding(0).unwrap(), first);
        } else {
            let graph = Model::load_from_reader(data.as_slice(), Default::default())?;
            assert_eq!(graph.logits(&[1, 2], false)?.len(), 128);
        }
    }
    Ok(())
}
#[test]
fn window_pattern() -> Result<()> {
    let key = "attention.sliding_window_pattern";
    let info = fixture(GEMMA2, 4, vec![], "-")?.dense_layers()?;
    assert_eq!(
        info.iter().map(|l| l.window).collect::<Vec<_>>(),
        [Some(4096), None, Some(4096), None]
    );
    let info = fixture(
        GEMMA3,
        2,
        vec![
            ("attention.sliding_window", Value::U32(64)),
            (
                key,
                Value::Array(7, vec![Value::Bool(false), Value::Bool(true)]),
            ),
        ],
        "-",
    )?
    .dense_layers()?;
    assert_eq!((info[0].window, info[0].rope_base), (None, Some(50000.)));
    assert_eq!(
        (info[1].window, info[1].rope_base),
        (Some(64), Some(10000.))
    );
    let info = fixture(SMOLLM3, 4, vec![], "-")?.dense_layers()?;
    assert_eq!(info[3].rope_base, None);
    let err = fixture(
        GEMMA2,
        2,
        vec![(key, Value::Array(7, vec![Value::Bool(true)]))],
        "-",
    )?
    .validate_dense()
    .unwrap_err();
    assert!(err.to_string().contains(key));
    Ok(())
}
#[test]
fn bad_layout_fields() -> Result<()> {
    for (arch, key, v) in [
        (GEMMA2, "attn_logit_softcapping", Value::F32(f32::NAN)),
        (MINICPM, "embedding_scale", Value::U32(1)),
        (OLMO, "attention.clamp_kqv", Value::Bool(true)),
        (MISTRAL3, "realtime_delay_tokens", Value::F32(1.)),
    ] {
        let err = fixture(arch, 1, vec![(key, v)], "-")?
            .validate_dense()
            .unwrap_err();
        assert!(err.to_string().contains(key), "{err}");
    }
    Ok(())
}
#[test]
fn grouped_query_forward() -> Result<()> {
    for arch in [
        MOSHI,
        PLAMO3,
        COGVLM,
        HUNYUAN_VL,
        MISTRAL4,
        SPARK2_5,
        ERGO,
        MAION_CODER,
        DOMYN_EDGE,
        BIENENELFE1,
        KOLIBRI1,
        MAPLE,
        PLM,
        CHAMELEON,
        TALKIE,
        MAINCODER,
        NANBEIGE,
        JAIS,
        PANGU_EMBED,
        CLOVER_MOE,
        FLINT,
        COHERE2MOE,
        MINICPM5_MOE,
        LAGUNA,
        MELLUM,
        STEP35,
        MIMO2,
        AFMOE,
        MINIMAX_M3,
        OPENAI_MOE,
        MINIMAX_M2,
        RWKV6QWEN2,
        ARWKV7,
        KIMI_LINEAR,
        BAILINGMOE3,
        BITNET,
        SMALLTHINKER,
        APERTUS,
        EXAONE_MOE,
        DOTS1,
        HUNYUAN_DENSE,
        HUNYUAN_MOE,
        EXAONE4,
        BAILINGMOE,
        BAILINGMOE2,
        FALCON_H1,
        NEMOTRON_H_MOE,
        NEMOTRON_H,
        LFM2,
        LFM2MOE,
        LFM3,
        MINICPM3,
        PADDLEOCR,
        DEEPSEEK2OCR,
        GLM_DSA,
        ERNIE4_5,
        ERNIE4_5_MOE,
        CHATGLM,
        GLM4,
        GLM4_MOE,
        DEEPSEEK,
        ARCTIC,
        PHIMOE,
        OLMOE,
        PLAMO,
        COMMAND_R,
        COHERE2,
        OPENELM,
        GRANITE_SWITCH,
        GRANITE_MOE,
        GRANITE_SWA,
        GRANITE_HYBRID,
        QWEN3TTS,
        QWEN3VL,
        QWEN3VLMOE,
        QWEN35MOE,
        XVERSE,
        ORION,
        CODESHELL,
        ARCEE,
        EXAONE,
        SEED_OSS,
        JAIS2,
        NEMOTRON,
        OLMO,
        OLMO2,
        INTERNLM2,
        SMOLLM3,
        MINICPM,
        GRANITE,
        MISTRAL3,
        BAICHUAN,
        BLOOM,
        REFACT,
        STARCODER,
        STARCODER2,
        STABLELM,
        QWEN,
        QWEN2VL,
        LLAMA,
        LLAMA4,
        QWEN2,
        QWEN3,
        QWEN3MOE,
        QWEN35,
        QWEN3NEXT,
        GEMMA,
        GEMMA2,
        GEMMA3,
        GEMMA4,
        PHI2,
        PHI3,
        GPT2,
        DEEPSEEK2,
        DEEPSEEK32,
        QWEN2MOE,
        GROK,
        DBRX,
        MAMBA,
        MAMBA2,
        JAMBA,
        RWKV6,
        RWKV7,
        DECI,
        FALCON,
        GPTNEOX,
        MPT,
    ] {
        let mut extra = if matches!(arch, QWEN35 | CLOVER_MOE | QWEN35MOE | QWEN3NEXT) {
            vec![
                ("ssm.conv_kernel", Value::U32(3)),
                ("ssm.inner_size", Value::U32(16)),
                ("ssm.state_size", Value::U32(4)),
                ("ssm.group_count", Value::U32(2)),
                ("ssm.time_step_rank", Value::U32(4)),
                (
                    "rope.dimension_sections",
                    Value::Array(4, (0..4).map(|_| Value::U32(1)).collect()),
                ),
            ]
        } else if matches!(
            arch,
            OPENAI_MOE | MINIMAX_M2 | SMALLTHINKER | MELLUM | QWEN3MOE | QWEN3VLMOE | LLAMA4
        ) {
            vec![
                ("interleave_moe_layer_step", Value::U32(2)),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_feed_forward_length", Value::U32(20)),
            ]
        } else {
            vec![]
        };
        if arch == PLAMO3 {
            extra.extend([
                ("attention.value_length", Value::U32(6)),
                ("attention.sliding_window", Value::U32(2)),
                ("attention.sliding_window_pattern", Value::U32(2)),
            ]);
        }
        if arch == SPARK2_5 {
            extra = spark_fields(vec![1, 0, 1, 0], 2, 500.);
        }
        if arch == ERGO {
            extra = ergo_fields(1, 0);
        }
        if arch == MAION_CODER {
            extra = maion_fields(2, 6, 2);
        }
        if arch == DOMYN_EDGE {
            extra = domyn_fields(4, 2, vec![1, 0, 0, 1]);
        }
        if matches!(arch, BIENENELFE1 | KOLIBRI1) {
            extra = bienenelfe_fields(1, 2, true);
        }
        if arch == MAPLE {
            extra = maple_fields(vec![1, 0, 1, 0], 0.5);
        }
        if matches!(arch, LFM2 | LFM2MOE | LFM3) {
            extra.extend(liquid_fields(arch));
        }
        if arch == CLOVER_MOE {
            extra.retain(|(k, _)| *k != "rope.dimension_sections");
            extra.extend([
                ("full_attention_interval", Value::U32(4)),
                ("expert_shared_count", Value::U32(1)),
                ("expert_shared_feed_forward_length", Value::U32(40)),
            ]);
        }
        if matches!(arch, QWEN3NEXT | CLOVER_MOE | QWEN35MOE) {
            extra.extend([
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_feed_forward_length", Value::U32(20)),
            ]);
        }
        if matches!(arch, GEMMA2 | GEMMA3) {
            extra.extend([
                ("attention.sliding_window", Value::U32(2)),
                ("final_logit_softcapping", Value::F32(0.25)),
            ]);
        }
        if arch == GEMMA4 {
            extra.extend(gemma4_fields());
        }
        if matches!(
            arch,
            KIMI_LINEAR | BAILINGMOE3 | MISTRAL4 | DEEPSEEK2 | DEEPSEEK32 | GLM_DSA
        ) {
            extra.extend(latent_fields(arch));
        } else if matches!(arch, MINICPM3 | PLM) {
            if arch == MINICPM3 {
                extra.push(("attention.q_lora_rank", Value::U32(6)));
            }
            extra.extend([
                ("attention.kv_lora_rank", Value::U32(6)),
                ("attention.value_length", Value::U32(5)),
                ("rope.dimension_count", Value::U32(4)),
            ]);
        }
        if matches!(
            arch,
            QWEN2MOE
                | GROK
                | DBRX
                | PHIMOE
                | OLMOE
                | ARCTIC
                | DEEPSEEK
                | BAILINGMOE
                | EXAONE_MOE
                | LAGUNA
                | FLINT
                | COHERE2MOE
                | MINICPM5_MOE
                | AFMOE
                | MINIMAX_M3
                | DOTS1
                | HUNYUAN_MOE
                | BAILINGMOE2
                | DEEPSEEK2OCR
                | GLM4_MOE
                | ERNIE4_5_MOE
        ) {
            extra.extend([
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
            ]);
        }
        if matches!(arch, TALKIE | COMMAND_R | COHERE2 | COHERE2MOE) {
            extra.push(("logit_scale", Value::F32(0.5)));
        }
        if matches!(arch, COHERE2 | COHERE2MOE) {
            extra.push(("attention.sliding_window", Value::U32(2)));
        }
        if arch == ERNIE4_5_MOE {
            extra.extend([
                ("leading_dense_block_count", Value::U32(1)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_shared_feed_forward_length", Value::U32(40)),
                ("interleave_moe_layer_step", Value::U32(1)),
            ]);
        }
        if arch == APERTUS {
            extra.extend(apertus_params());
        }
        if arch == OPENAI_MOE {
            extra.push(("attention.sliding_window", Value::U32(2)));
        }
        if matches!(arch, STEP35 | MIMO2) {
            extra.extend(interleaved_fields(arch));
        }
        if arch == FLINT {
            extra.extend(flint_fields());
        }
        if arch == MINICPM5_MOE {
            extra.push(("expert_weights_norm", Value::Bool(true)));
        }
        if matches!(arch, LAGUNA | MELLUM | AFMOE) {
            extra.push(("attention.sliding_window", Value::U32(2)));
        }
        if arch == MINIMAX_M3 {
            extra.extend(msa_fields(3, 1));
        }
        if arch == MINIMAX_M2 {
            extra.extend([
                ("rope.dimension_count", Value::U32(4)),
                ("expert_gating_func", Value::U32(2)),
            ]);
        }
        if arch == SMALLTHINKER {
            extra.push(("expert_gating_func", Value::U32(1)));
        }
        if arch == EXAONE_MOE {
            extra.extend([
                ("attention.sliding_window", Value::U32(2)),
                ("expert_shared_feed_forward_length", Value::U32(40)),
            ]);
        }
        if matches!(arch, BAILINGMOE2 | AFMOE | MINIMAX_M3 | DOTS1 | EXAONE_MOE) {
            extra.push(("expert_gating_func", Value::U32(2)));
        }
        if matches!(
            arch,
            HUNYUAN_MOE
                | EXAONE_MOE
                | LAGUNA
                | FLINT
                | COHERE2MOE
                | MINICPM5_MOE
                | AFMOE
                | MINIMAX_M3
                | DOTS1
                | BAILINGMOE
                | BAILINGMOE2
                | DEEPSEEK
                | DEEPSEEK2OCR
                | GLM4_MOE
        ) {
            extra.extend([
                ("leading_dense_block_count", Value::U32(1)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_shared_count", Value::U32(2)),
                ("expert_weights_scale", Value::F32(1.3)),
            ]);
        }
        if arch == DBRX {
            extra.push(("attention.clamp_kqv", Value::F32(0.25)))
        }
        extra.extend(hybrid_fields(arch));
        if matches!(arch, RWKV6QWEN2 | ARWKV7 | RWKV6 | RWKV7) {
            extra.push(("wkv.head_size", Value::U32(4)));
            let names: &[&str] = if matches!(arch, RWKV6 | RWKV6QWEN2) {
                &["time_mix_extra_dim", "time_decay_extra_dim"]
            } else {
                &[
                    "attention.decay_lora_rank",
                    "attention.iclr_lora_rank",
                    "attention.value_residual_mix_lora_rank",
                    "attention.gate_lora_rank",
                ]
            };
            for &n in names {
                extra.push((n, Value::U32(3)))
            }
        }
        if arch == GPTNEOX {
            extra.push(("use_parallel_residual", Value::Bool(true)))
        }
        if arch == MPT {
            extra.push(("attention.max_alibi_bias", Value::F32(8.)))
        }
        if matches!(
            arch,
            HUNYUAN_VL | QWEN2VL | PADDLEOCR | QWEN3TTS | QWEN3VL | QWEN3VLMOE
        ) {
            extra.push((
                "rope.dimension_sections",
                Value::Array(4, [2, 1, 1, 0].into_iter().map(Value::U32).collect()),
            ))
        }
        if matches!(arch, GRANITE_MOE | GRANITE_SWA) {
            extra.extend([
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_shared_feed_forward_length", Value::U32(12)),
            ]);
        }
        if arch == GRANITE_SWA {
            extra.extend([
                ("attention.sliding_window", Value::U32(2)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(4, [1, 0, 1, 0].into_iter().map(Value::U32).collect()),
                ),
                (
                    "attention.rope_pattern",
                    Value::Array(4, [0, 1, 0, 1].into_iter().map(Value::U32).collect()),
                ),
            ]);
        }
        if arch == GRANITE_SWITCH {
            extra.extend(switch_fields());
        }
        if matches!(
            arch,
            GRANITE | GRANITE_SWITCH | GRANITE_MOE | GRANITE_SWA | GRANITE_HYBRID
        ) {
            extra.extend([
                ("logit_scale", Value::F32(2.)),
                ("embedding_scale", Value::F32(1.5)),
                ("residual_scale", Value::F32(0.75)),
            ]);
        }
        if arch == MOSHI {
            extra.push(("attention.sliding_window", Value::U32(2)));
        }
        if arch == MISTRAL3 {
            extra.push(("realtime_delay_tokens", Value::U32(3)))
        }
        let file = fixture(arch, 4, extra, "-")?;
        let mut data = vec![];
        file.save(&mut data)?;
        let model = Model::load_from_reader(data.as_slice(), Default::default())?;
        if matches!(
            arch,
            COHERE2 | COHERE2MOE | LAGUNA | MELLUM | AFMOE | EXAONE_MOE
        ) {
            check_window_schedule(&model, arch)?;
        }
        if matches!(
            arch,
            RWKV6
                | RWKV7
                | RWKV6QWEN2
                | ARWKV7
                | MAMBA
                | MAMBA2
                | JAMBA
                | GRANITE_HYBRID
                | NEMOTRON_H
                | NEMOTRON_H_MOE
                | FALCON_H1
                | QWEN35
                | QWEN35MOE
                | QWEN3NEXT
                | CLOVER_MOE
                | KIMI_LINEAR
                | BAILINGMOE3
        ) {
            check_recurrent_cache(&model, arch)?;
        }
        let mut session = model.session(false)?;
        let first = session.extend(&[2, 4, 8])?;
        let second = session.decode(16)?;
        session.truncate(2);
        assert_eq!(session.extend(&[8, 16])?, second);
        assert_eq!(second.len(), 128);
        if matches!(arch, GEMMA2 | GEMMA3) {
            assert!(second.iter().all(|v| v.abs() <= 0.25))
        }
        assert_ne!(first, second);
        assert_ne!(second, model.logits(&[16], false)?);
        let online = model.logits(&[2, 4, 8, 16], true)?;
        for (x, y) in second.iter().zip(online) {
            assert!((x - y).abs() < 1e-5)
        }
    }
    Ok(())
}
#[test]
fn gemma_local_mask() -> Result<()> {
    for arch in [GEMMA2, GEMMA3] {
        let mut bytes = vec![];
        fixture(
            arch,
            1,
            vec![("attention.sliding_window", Value::U32(2))],
            "-",
        )?
        .save(&mut bytes)?;
        let m = Model::load_from_reader(bytes.as_slice(), Default::default())?;
        let a = m.logits(&[1, 2, 3], false)?;
        assert_eq!(a, m.logits(&[4, 2, 3], false)?);
        assert_ne!(a, m.logits(&[1, 4, 3], false)?);
    }
    Ok(())
}

#[test]
fn deepstack_rows() -> Result<()> {
    use vexa_llama_rs::{BatchExt, Context, Input};
    for arch in [QWEN3TTS, QWEN3VL, QWEN3VLMOE] {
        let load = |layers| {
            let mut fields = vec![
                ("n_deepstack_layers", Value::U32(layers)),
                (
                    "rope.dimension_sections",
                    Value::Array(4, [2, 1, 1, 0].into_iter().map(Value::U32).collect()),
                ),
            ];
            if arch == QWEN3VLMOE {
                fields.extend([
                    ("expert_count", Value::U32(4)),
                    ("expert_used_count", Value::U32(2)),
                    ("expert_feed_forward_length", Value::U32(20)),
                ]);
            }
            let mut bytes = vec![];
            fixture(arch, 4, fields, "-")?.save(&mut bytes)?;
            Model::load_from_reader(bytes.as_slice(), Default::default())
        };
        assert!(load(5).is_err());
        let model = load(2)?;
        let run = |row: Vec<f32>| -> Result<Vec<f32>> {
            let mut c = Context::new(&model, Default::default())?;
            let mut batch = BatchExt::prompt(&[0], 0);
            batch.rows[0].input = Input::Embedding(row);
            c.process(&batch)?;
            let output = c.logits(0).unwrap().to_vec();
            let state = c.state_get()?;
            let next = BatchExt::prompt(&[7], 0);
            c.process(&next)?;
            let expected = c.logits(0).unwrap().to_vec();
            c.state_set(&state)?;
            c.process(&next)?;
            assert_eq!(c.logits(0).unwrap(), expected);
            Ok(output)
        };
        assert!(run(vec![0.; 47]).is_err());
        assert!(run(vec![0.; 49]).is_err());
        let mut row = vec![0.; 48];
        row[0] = 1.;
        let base = run(row.clone())?;
        row[16] = 1.;
        let first = run(row.clone())?;
        row.swap(16, 32);
        let second = run(row)?;
        assert_ne!(base, first);
        assert_ne!(base, second);
        assert_ne!(first, second);
    }
    Ok(())
}

#[test]
fn granite_attention_sinks() -> Result<()> {
    let build = |window, shared| -> Result<Vec<u8>> {
        let model = fixture(
            GRANITE_SWA,
            1,
            vec![
                ("logit_scale", Value::F32(1.)),
                ("attention.sliding_window", Value::U32(window)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(4, vec![Value::U32(1)]),
                ),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_shared_feed_forward_length", Value::U32(shared)),
            ],
            "-",
        )?;
        let mut bytes = Vec::new();
        model.save(&mut bytes)?;
        Ok(bytes)
    };
    for bad in [build(0, 12)?, build(1, 13)?] {
        assert!(Model::load_from_reader(bad.as_slice(), Default::default()).is_err());
    }
    let bytes = build(1, 12)?;
    let run = |sink: f32| -> Result<Vec<f32>> {
        let mut file = gguf::Model::parse(&bytes)?;
        let values = sink.to_le_bytes().repeat(2);
        file.tensors
            .iter_mut()
            .find(|t| t.name == "blk.0.attn_sinks.weight")
            .unwrap()
            .data = &values;
        let model = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
        let slow = model.logits(&[2, 4, 8], false)?;
        let online = model.logits(&[2, 4, 8], true)?;
        assert_eq!(slow, model.logits(&[7, 6, 8], false)?);
        assert!(slow.iter().zip(online).all(|(a, b)| (a - b).abs() < 1e-5));
        Ok(slow)
    };
    let low = run(-1000.)?;
    let high = run(1000.)?;
    assert_ne!(low, high);
    assert_ne!(run(0.)?, high);
    Ok(())
}
fn switch_fields() -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("adapters.count", Value::U32(2)),
        ("adapters.lora_rank", Value::U32(2)),
        (
            "adapters.token_ids_activate",
            Value::Array(4, vec![Value::U32(8), Value::U32(9)]),
        ),
        (
            "adapters.token_ids_substitute",
            Value::Array(4, vec![Value::U32(3), Value::U32(3)]),
        ),
    ]
}

#[test]
fn switched_adapters() -> Result<()> {
    let mut fields = switch_fields();
    fields.push(("logit_scale", Value::F32(1.)));
    let mut bytes = vec![];
    fixture(GRANITE_SWITCH, 2, fields, "-")?.save(&mut bytes)?;
    let load = |bytes: &[u8]| Model::load_from_reader(bytes, Default::default());
    let m = load(&bytes)?;
    assert_ne!(m.logits(&[8, 1], false)?, m.logits(&[9, 1], false)?);
    let mut s = m.session(false)?;
    s.extend(&[8, 2, 9])?;
    s.truncate(1);
    assert_eq!(s.extend(&[2, 4])?, m.logits(&[8, 2, 4], false)?);
    let mut file = gguf::Model::parse(&bytes)?;
    let zero = vec![0; 4096];
    for t in &mut file.tensors {
        if t.name.ends_with(".lora_b") {
            t.data = &zero[..t.data.len()];
        }
    }
    let base = load(&file.encode()?)?;
    assert_eq!(
        base.logits(&[8, 9, 2], false)?,
        base.logits(&[3, 3, 2], false)?
    );
    file.tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_q.lora_a")
        .unwrap()
        .dims
        .swap(1, 2);
    assert!(load(&file.encode()?).is_err());
    Ok(())
}

// Equal experts with equal gate scores isolate top-k renormalization.
#[test]
fn expert_mass() -> Result<()> {
    for arch in [PHIMOE, OLMOE] {
        let run = |used| -> Result<Vec<f32>> {
            let model = fixture(
                arch,
                1,
                vec![
                    ("expert_count", Value::U32(4)),
                    ("expert_used_count", Value::U32(used)),
                ],
                "-",
            )?;
            let mut bytes = vec![];
            model.save(&mut bytes)?;
            let mut file = gguf::Model::parse(&bytes)?;
            let data: Vec<_> = file
                .tensors
                .iter()
                .map(|t| {
                    if t.name.contains("ffn_gate_inp") {
                        vec![0; t.data.len()]
                    } else if t.name.contains("_exps.weight") {
                        t.data[..t.data.len() / 4].repeat(4)
                    } else {
                        t.data.to_vec()
                    }
                })
                .collect();
            for (tensor, row) in file.tensors.iter_mut().zip(&data) {
                tensor.data = row;
            }
            let m = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
            m.logits(&[3, 7], false)
        };
        let one = run(1)?;
        let two = run(2)?;
        if arch == PHIMOE {
            assert_eq!(one, two);
        } else {
            assert_ne!(one, two);
        }
    }
    Ok(())
}

#[test]
fn cohere_local_and_global() -> Result<()> {
    let run = |pattern, ids: &[usize]| -> Result<Vec<f32>> {
        let model = fixture(
            COHERE2,
            1,
            vec![
                ("logit_scale", Value::F32(0.5)),
                ("attention.sliding_window", Value::U32(1)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(4, vec![Value::U32(pattern)]),
                ),
            ],
            "-",
        )?;
        let mut bytes = vec![];
        model.save(&mut bytes)?;
        Model::load_from_reader(bytes.as_slice(), Default::default())?.logits(ids, false)
    };
    assert_eq!(run(1, &[3, 7])?, run(1, &[4, 7])?);
    assert_ne!(run(0, &[3, 7])?, run(0, &[4, 7])?);
    Ok(())
}

// mirrors: src/models/glm4-moe.cpp. Bias changes ranking only.
#[test]
fn glm_expert_selection() -> Result<()> {
    let run = |gating: u32, normalize: bool, bias: [f32; 4], shared: u32| -> Result<Vec<f32>> {
        let model = fixture(
            GLM4_MOE,
            2,
            vec![
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(1)),
                ("leading_dense_block_count", Value::U32(1)),
                ("expert_shared_count", Value::U32(shared)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_gating_func", Value::U32(gating)),
                ("expert_weights_norm", Value::Bool(normalize)),
            ],
            "-",
        )?;
        let mut bytes = vec![];
        model.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let values: Vec<_> = bias.into_iter().flat_map(f32::to_le_bytes).collect();
        file.tensors
            .iter_mut()
            .find(|t| t.name == "blk.1.exp_probs_b.bias")
            .unwrap()
            .data = &values;
        if shared == 0 {
            file.tensors.retain(|t| !t.name.ends_with("_shexp.weight"));
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7], false)
    };
    let first = [5., 0., 0., 0.];
    let a = run(0, false, first, 2)?;
    assert_eq!(a, run(2, false, [50., 0., 0., 0.], 2)?);
    assert_ne!(a, run(2, false, [0., 5., 0., 0.], 2)?);
    assert_ne!(a, run(1, false, first, 2)?);
    assert_ne!(a, run(2, true, first, 2)?);
    assert_ne!(a, run(2, false, first, 0)?);
    assert!(run(9, false, first, 2).is_err());
    Ok(())
}

fn latent_fields(arch: Arch) -> Vec<(&'static str, Value<'static>)> {
    let mut extra = vec![];
    extra.extend([
        ("attention.q_lora_rank", Value::U32(6)),
        ("attention.kv_lora_rank", Value::U32(6)),
        ("attention.key_length_mla", Value::U32(8)),
        ("attention.value_length_mla", Value::U32(5)),
        ("rope.dimension_count", Value::U32(4)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
        ("expert_shared_count", Value::U32(1)),
        ("leading_dense_block_count", Value::U32(1)),
    ]);
    if matches!(arch, KIMI_LINEAR | BAILINGMOE3) {
        extra.extend([
            ("kda.head_dim", Value::U32(8)),
            ("ssm.conv_kernel", Value::U32(3)),
            ("expert_gating_func", Value::U32(2)),
        ]);
        if arch == BAILINGMOE3 {
            extra.push(("kda.gate_lower_bound", Value::F32(-5.)));
        } else {
            extra.retain(|(k, _)| *k != "attention.q_lora_rank");
        }
    }
    if matches!(arch, DEEPSEEK32 | GLM_DSA) {
        extra.extend([
            ("attention.indexer.key_length", Value::U32(8)),
            ("attention.indexer.head_count", Value::U32(2)),
            ("attention.indexer.top_k", Value::U32(2)),
            ("expert_gating_func", Value::U32(2)),
            ("expert_weights_norm", Value::Bool(true)),
        ]);
    }
    extra
}

#[test]
fn shared_indexer_replay() -> Result<()> {
    let load = |pattern: [u32; 4], strip: bool| {
        let mut fields = latent_fields(GLM_DSA);
        fields.push((
            "attention.indexer.types",
            Value::Array(4, pattern.into_iter().map(Value::U32).collect()),
        ));
        let mut bytes = vec![];
        fixture(GLM_DSA, 4, fields, "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        if strip {
            file.tensors.retain(|t| {
                !t.name.starts_with("blk.1.indexer.") && !t.name.starts_with("blk.3.indexer.")
            });
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())
    };
    assert!(load([0, 1, 1, 1], false).is_err());
    let full = load([1; 4], false)?;
    let shared = load([1, 0, 1, 0], true)?;
    let ids = [1, 7, 5, 12, 10, 9, 25, 4];
    let expected = shared.logits(&ids, false)?;
    assert_ne!(expected, full.logits(&ids, false)?);
    assert_eq!(expected, load([1, 0, 1, 0], false)?.logits(&ids, false)?);
    let mut session = shared.session(false)?;
    session.extend(&ids)?;
    session.truncate(3);
    assert_eq!(session.extend(&ids[3..])?, expected);
    Ok(())
}

fn liquid_fields(arch: Arch) -> Vec<(&'static str, Value<'static>)> {
    let mut fields = vec![
        ("shortconv.l_cache", Value::U32(3)),
        (
            "attention.head_count_kv",
            Value::Array(4, [0, 1, 0, 1].into_iter().map(Value::U32).collect()),
        ),
    ];
    if arch == LFM2MOE {
        fields.extend([
            ("expert_count", Value::U32(4)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(20)),
            ("leading_dense_block_count", Value::U32(1)),
            ("expert_gating_func", Value::U32(2)),
        ]);
    }
    if arch == LFM3 {
        fields.extend([
            ("attention.sliding_window", Value::U32(2)),
            (
                "attention.sliding_window_pattern",
                Value::Array(4, [0, 1, 0, 0].into_iter().map(Value::U32).collect()),
            ),
            ("rope.freq_base_swa", Value::F32(10000.)),
        ]);
    }
    fields
}
#[test]
fn shortconv_validation() -> Result<()> {
    let load = |arch, omit, kernel| {
        let mut fields = liquid_fields(arch);
        fields[0].1 = Value::U32(kernel);
        let mut data = vec![];
        fixture(arch, 4, fields, omit)?.save(&mut data)?;
        Model::load_from_reader(data.as_slice(), Default::default())
    };
    assert!(load(LFM2, "-", 1).is_err());
    assert!(load(LFM2, "-", 4).is_err());
    assert!(load(LFM3, "blk.0.post_ffw_norm.weight", 3).is_err());
    assert!(load(LFM3, "blk.1.attn_gate.weight", 3).is_err());
    assert!(load(LFM2MOE, "blk.1.exp_probs_b.bias", 3).is_err());
    Ok(())
}

fn hybrid_fields(arch: Arch) -> Vec<(&'static str, Value<'static>)> {
    let mut extra = vec![];
    if arch == NEMOTRON_H_MOE {
        extra.extend([
            ("expert_count", Value::U32(4)),
            (
                "expert_used_count",
                Value::Array(4, [0, 2, 0, 1].into_iter().map(Value::U32).collect()),
            ),
            ("expert_feed_forward_length", Value::U32(20)),
            ("expert_shared_feed_forward_length", Value::U32(12)),
            ("moe_latent_size", Value::U32(8)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_weights_scale", Value::F32(1.5)),
        ]);
    }
    if matches!(
        arch,
        MAMBA | MAMBA2 | JAMBA | GRANITE_HYBRID | NEMOTRON_H | NEMOTRON_H_MOE | FALCON_H1
    ) {
        extra.extend([
            ("ssm.inner_size", Value::U32(32)),
            ("ssm.conv_kernel", Value::U32(3)),
            ("ssm.state_size", Value::U32(6)),
            ("ssm.time_step_rank", Value::U32(4)),
        ]);
        if matches!(
            arch,
            MAMBA2 | GRANITE_HYBRID | NEMOTRON_H | NEMOTRON_H_MOE | FALCON_H1
        ) {
            extra.push(("ssm.group_count", Value::U32(2)))
        }
        if matches!(arch, JAMBA | GRANITE_HYBRID) {
            extra.push((
                "attention.head_count_kv",
                Value::Array(4, (0..4).map(|i| Value::U32(i % 2)).collect()),
            ))
        }
    }

    extra
}

#[test]
fn parallel_hybrid_history() -> Result<()> {
    let mut bytes = vec![];
    fixture(FALCON_H1, 2, hybrid_fields(FALCON_H1), "-")?.save(&mut bytes)?;
    let tokens = [1, 4, 8, 7, 5];
    let load = |bytes: &[u8]| Model::load_from_reader(bytes, Default::default());
    let m = load(&bytes)?;
    let expected = m.logits(&tokens, false)?;
    let mut session = m.session(false)?;
    session.extend(&tokens[..2])?;
    assert!(session.extend(&[8, 7, 128]).is_err());
    assert_eq!(session.len(), 2);
    assert_eq!(session.extend(&tokens[2..])?, expected);
    let muted = |name: &str| -> Result<Vec<f32>> {
        let mut file = gguf::Model::parse(&bytes)?;
        let tensor = file.tensors.iter_mut().find(|t| t.name == name).unwrap();
        let zeros = vec![0; tensor.data.len()];
        tensor.data = &zeros;
        load(&file.encode()?)?.logits(&tokens, false)
    };
    for key in ["blk.0.attn_output.weight", "blk.0.ssm_out.weight"] {
        assert_ne!(expected, muted(key)?);
    }
    let mut file = gguf::Model::parse(&bytes)?;
    file.tensors.retain(|t| t.name != "blk.0.ssm_conv1d.bias");
    assert_eq!(
        muted("blk.0.ssm_conv1d.bias")?,
        load(&file.encode()?)?.logits(&tokens, false)?
    );
    Ok(())
}

#[test]
fn nemotron_expert_layout() -> Result<()> {
    let load = |omit| {
        let mut bytes = vec![];
        fixture(NEMOTRON_H_MOE, 4, hybrid_fields(NEMOTRON_H_MOE), omit)?.save(&mut bytes)?;
        Model::load_from_reader(bytes.as_slice(), Default::default())
    };
    for name in [
        "blk.1.ffn_latent_down.weight",
        "blk.3.ffn_latent_up.weight",
        "blk.3.ffn_up_shexp.weight",
        "blk.1.exp_probs_b.bias",
    ] {
        assert!(load(name).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn nemotron_layer_routing() -> Result<()> {
    let load = |used: [u32; 4]| {
        let mut fields = hybrid_fields(NEMOTRON_H_MOE);
        fields
            .iter_mut()
            .find(|f| f.0 == "expert_used_count")
            .unwrap()
            .1 = Value::Array(4, used.into_iter().map(Value::U32).collect());
        let mut data = vec![];
        fixture(NEMOTRON_H_MOE, 4, fields, "-")?.save(&mut data)?;
        Model::load_from_reader(data.as_slice(), Default::default())
    };
    assert!(load([0, 2, 0, 4]).is_err());
    assert!(load([0, 0, 0, 1]).is_err());
    let run = |used| load(used)?.logits(&[2, 5, 8], false);
    assert_ne!(run([0, 2, 0, 1])?, run([0, 2, 0, 2])?);
    assert_eq!(run([0, 2, 0, 1])?, run([2, 2, 2, 1])?);
    Ok(())
}

#[test]
fn bailing_router_modes() -> Result<()> {
    let run = |gating, normalize, shared| {
        reload_fixture(
            BAILINGMOE2,
            2,
            vec![
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("leading_dense_block_count", Value::U32(1)),
                ("expert_shared_count", Value::U32(1)),
                ("expert_shared_feed_forward_length", Value::U32(shared)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_gating_func", Value::U32(gating)),
                ("expert_weights_norm", Value::Bool(normalize)),
            ],
            "-",
        )?
        .logits(&[2, 3, 7], false)
    };
    let a = run(1, false, 40)?;
    assert_ne!(a, run(2, false, 40)?);
    assert_ne!(a, run(1, true, 40)?);
    assert!(run(1, false, 20).is_err());
    assert!(run(9, false, 40).is_err());
    Ok(())
}

#[test]
fn exaone_window() -> Result<()> {
    let run = |window| {
        reload_fixture(
            EXAONE4,
            64,
            vec![("attention.sliding_window", Value::U32(window))],
            "-",
        )?
        .logits(&[2, 3, 7], false)
    };
    assert_ne!(run(1)?, run(3)?);
    assert!(
        reload_fixture(
            EXAONE4,
            2,
            vec![("nextn_predict_layers", Value::U32(1))],
            "-"
        )
        .is_err()
    );
    Ok(())
}
fn reload_fixture(
    arch: Arch,
    layers: u32,
    extra: Vec<(&str, Value<'_>)>,
    omit: &str,
) -> Result<Model> {
    let mut bytes = vec![];
    fixture(arch, layers, extra, omit)?.save(&mut bytes)?;
    Model::load_from_reader(bytes.as_slice(), Default::default())
}

#[test]
fn exaone_moe_global_heads() -> Result<()> {
    let run = |period, window, base, omit| {
        reload_fixture(
            EXAONE_MOE,
            2,
            vec![
                ("attention.sliding_window", Value::U32(window)),
                ("attention.sliding_window_pattern", Value::U32(period)),
                ("rope.freq_base_swa", Value::F32(base)),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("leading_dense_block_count", Value::U32(1)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_shared_feed_forward_length", Value::U32(40)),
                ("expert_gating_func", Value::U32(2)),
            ],
            omit,
        )?
        .logits(&[2, 3, 7], false)
    };
    let global = run(1, 1, 100., "-")?;
    assert_eq!(global, run(1, 3, 50000., "-")?);
    assert!(run(1, 3, 50000., "blk.1.attn_q_norm.weight").is_err());
    let local = run(4, 3, 100., "-")?;
    assert_ne!(global, local);
    assert_ne!(local, run(4, 3, 50000., "-")?);
    assert_ne!(local, run(4, 1, 100., "-")?);
    Ok(())
}

#[test]
fn hunyuan_frequency_base() -> Result<()> {
    let model = |alpha| {
        reload_fixture(
            HUNYUAN_DENSE,
            2,
            vec![("rope.scaling.alpha", Value::F32(alpha))],
            "-",
        )
    };
    let a = model(1.)?;
    let b = model(8.)?;
    assert_eq!(a.logits(&[3], false)?, b.logits(&[3], false)?);
    assert_ne!(a.logits(&[3, 5, 7], false)?, b.logits(&[3, 5, 7], false)?);
    assert!(model(f32::MAX).is_err());
    Ok(())
}

fn apertus_params() -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("xielu.alpha_n", Value::F32(1.)),
        ("xielu.alpha_p", Value::F32(0.8)),
        ("xielu.beta", Value::F32(0.5)),
        ("xielu.eps", Value::F32(-1e-6)),
    ]
}

#[test]
fn apertus_coefficients() -> Result<()> {
    let run = |value| {
        let mut p = apertus_params();
        p[0].1 = value;
        reload_fixture(APERTUS, 2, p, "-")?.logits(&[2, 3, 7], false)
    };
    let pair = |a, b| Value::Array(6, vec![Value::F32(a), Value::F32(b)]);
    let a = run(Value::F32(1.))?;
    assert_eq!(a, run(pair(1., 1.))?);
    assert_ne!(a, run(pair(1., 2.))?);
    assert!(run(pair(1., f32::NAN)).is_err());
    assert!(run(Value::Array(6, vec![Value::F32(1.)])).is_err());
    Ok(())
}

#[test]
fn smallthinker_schedule() -> Result<()> {
    let run = |window, gating, base| {
        reload_fixture(
            SMALLTHINKER,
            5,
            vec![
                ("attention.sliding_window", Value::U32(window)),
                ("rope.freq_base_swa", Value::F32(base)),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_gating_func", Value::U32(gating)),
            ],
            "-",
        )?
        .logits(&[2, 3, 7], false)
    };
    let a = run(1, 1, 100.)?;
    assert_eq!(a, run(4096, 1, 100.)?);
    assert_ne!(a, run(1, 2, 100.)?);
    assert_ne!(a, run(1, 1, 50000.)?);
    assert_eq!(run(0, 1, 100.)?, run(0, 1, 50000.)?);
    assert!(run(1, 9, 100.).is_err());
    Ok(())
}
#[test]
fn bitnet_sub_norms() {
    for key in ["blk.0.attn_sub_norm.weight", "blk.0.ffn_sub_norm.weight"] {
        assert!(reload_fixture(BITNET, 2, vec![], key).is_err());
    }
}

#[test]
fn kda_hybrid_controls() -> Result<()> {
    let run = |arch, omit, extra: Vec<(&'static str, Value<'static>)>| {
        let mut fields = latent_fields(arch);
        for (key, value) in extra {
            fields.retain(|(k, _)| *k != key);
            fields.push((key, value));
        }
        reload_fixture(arch, 4, fields, omit)?.logits(&[2, 3, 7, 5, 9], false)
    };
    for arch in [KIMI_LINEAR, BAILINGMOE3] {
        for key in [
            "blk.0.ssm_dt.bias",
            "blk.2.ssm_conv1d_v.weight",
            "blk.1.attn_k_b.weight",
            "blk.3.exp_probs_b.bias",
        ] {
            assert!(run(arch, key, vec![]).is_err(), "{arch:?} {key}");
        }
        assert!(run(arch, "-", vec![("kda.head_dim", Value::U32(0))]).is_err());
    }
    let base = run(BAILINGMOE3, "-", vec![])?;
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        assert_ne!(base, run(BAILINGMOE3, "-", vec![(key, Value::F32(0.01))])?);
    }
    assert!(
        run(
            BAILINGMOE3,
            "-",
            vec![("kda.gate_lower_bound", Value::F32(0.))]
        )
        .is_err()
    );
    assert_ne!(
        base,
        run(
            BAILINGMOE3,
            "-",
            vec![("kda.gate_lower_bound", Value::F32(-1.))]
        )?
    );
    assert!(run(BAILINGMOE3, "blk.1.attn_gate.weight", vec![]).is_err());
    assert!(run(KIMI_LINEAR, "blk.0.ssm_g_b.weight", vec![]).is_err());
    Ok(())
}

#[test]
fn qrwkv_grouped_heads() -> Result<()> {
    let m = fixture(
        RWKV6QWEN2,
        2,
        vec![
            ("wkv.head_size", Value::U32(4)),
            ("time_mix_extra_dim", Value::U32(3)),
            ("time_decay_extra_dim", Value::U32(3)),
        ],
        "-",
    )?;
    let mut bytes = vec![];
    m.save(&mut bytes)?;
    let run = |heads: u32| -> Result<Vec<f32>> {
        let mut file = gguf::Model::parse(&bytes)?;
        file.metadata
            .iter_mut()
            .find(|(k, _)| k.ends_with(".attention.head_count_kv"))
            .unwrap()
            .1 = Value::U32(heads);
        let kv = |name: &str| {
            name.ends_with("time_mix_key.weight") || name.ends_with("time_mix_value.weight")
        };
        let expanded: Vec<_> = file
            .tensors
            .iter()
            .filter(|t| kv(t.name))
            .map(|t| t.data.repeat(if heads == 0 { 4 } else { heads as usize }))
            .collect();
        for (t, data) in file
            .tensors
            .iter_mut()
            .filter(|t| kv(t.name))
            .zip(&expanded)
        {
            t.dims[1] = data.len() as u64 / 64;
            t.data = data;
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7, 9], false)
    };
    let reference = run(4)?;
    for heads in [0, 1, 2] {
        assert_eq!(reference, run(heads)?);
    }
    assert!(run(3).is_err());
    Ok(())
}

#[test]
fn arwkv_gate_layout() -> Result<()> {
    let m = fixture(
        ARWKV7,
        2,
        vec![
            ("wkv.head_size", Value::U32(4)),
            ("attention.decay_lora_rank", Value::U32(3)),
            ("attention.iclr_lora_rank", Value::U32(3)),
            ("attention.value_residual_mix_lora_rank", Value::U32(3)),
            ("attention.gate_lora_rank", Value::U32(3)),
        ],
        "-",
    )?;
    let mut bytes = vec![];
    m.save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    let run = |f: &gguf::Model<'_>| {
        Model::load_from_reader(f.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7, 9], false)
    };
    let gated = run(&file)?;
    file.tensors
        .retain(|t| !t.name.ends_with("time_mix_g2.weight"));
    assert!(run(&file).is_err());
    file.tensors
        .retain(|t| !t.name.ends_with("time_mix_g1.weight"));
    file.metadata
        .retain(|(k, _)| !k.ends_with("attention.gate_lora_rank"));
    for t in file
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("time_mix_lerp_fused.weight"))
    {
        t.dims[3] = 5;
        t.data = &t.data[..16 * 5 * 4];
    }
    let plain = run(&file)?;
    assert!(plain.iter().all(|v| v.is_finite()));
    assert_ne!(gated, plain);
    Ok(())
}

#[test]
fn openai_selected_experts() -> Result<()> {
    let run =
        |window, expert: usize, gate: f32, up: f32, down: f32, unused: f32| -> Result<Vec<f32>> {
            let m = fixture(
                OPENAI_MOE,
                1,
                vec![
                    ("attention.sliding_window", Value::U32(window)),
                    ("expert_count", Value::U32(4)),
                    ("expert_used_count", Value::U32(2)),
                    ("expert_feed_forward_length", Value::U32(20)),
                ],
                "-",
            )?;
            let mut bytes = vec![];
            m.save(&mut bytes)?;
            let mut file = gguf::Model::parse(&bytes)?;
            let zeros = vec![0u8; 16 * 4 * 4];
            let router: Vec<_> = [2., 1., unused, -2.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let mut biases = vec![];
            for (key, n, value) in [("gate", 20, gate), ("up", 20, up), ("down", 16, down)] {
                let name = format!("blk.0.ffn_{key}_exps.bias");
                let mut data = file
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .unwrap()
                    .data
                    .to_vec();
                let offset = expert * n * 4;
                data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                biases.push((name, data));
            }
            for t in &mut file.tensors {
                match t.name {
                    "blk.0.ffn_gate_inp.weight" => t.data = &zeros,
                    "blk.0.ffn_gate_inp.bias" => t.data = &router,
                    _ => {
                        if let Some((_, data)) = biases.iter().find(|(k, _)| k == t.name) {
                            t.data = data;
                        }
                    }
                }
            }
            Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
                .logits(&[2, 3, 7], false)
        };
    let a = run(2, 0, 20., 20., 0., 0.)?;
    assert_eq!(a, run(2, 0, 40., 40., 0., 0.9)?);
    assert_ne!(a, run(2, 0, 20., 20., 1., 0.)?);
    assert_ne!(a, run(1, 0, 20., 20., 0., 0.)?);
    assert_eq!(run(2, 3, 0., 0., 0., 0.)?, run(2, 3, 30., 30., 30., 0.)?);
    Ok(())
}

#[test]
fn minimax_partial_rotary() -> Result<()> {
    let run = |rot, gating| {
        reload_fixture(
            MINIMAX_M2,
            2,
            vec![
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_feed_forward_length", Value::U32(20)),
                ("expert_gating_func", Value::U32(gating)),
                ("rope.dimension_count", Value::U32(rot)),
            ],
            "-",
        )
    };
    let partial = run(4, 2)?;
    let full = run(8, 2)?;
    assert_eq!(partial.logits(&[2], false)?, full.logits(&[2], false)?);
    let a = partial.logits(&[2, 3, 7], false)?;
    assert_ne!(a, full.logits(&[2, 3, 7], false)?);
    assert_ne!(a, run(4, 1)?.logits(&[2, 3, 7], false)?);
    assert!(run(3, 2).is_err());
    assert!(run(4, 9).is_err());
    Ok(())
}

fn msa_fields(top: u32, local: u32) -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("attention.indexer.block_size", Value::U32(2)),
        ("attention.indexer.head_count", Value::U32(1)),
        ("attention.indexer.key_length", Value::U32(6)),
        ("attention.indexer.top_k", Value::U32(top)),
        ("attention.indexer.local_blocks", Value::U32(local)),
        ("rope.dimension_count", Value::U32(4)),
    ]
}

fn hybrid_expert_fields() -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("leading_dense_block_count", Value::U32(1)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
        ("expert_shared_count", Value::U32(2)),
        ("expert_weights_norm", Value::Bool(true)),
    ]
}
#[test]
fn minimax_sparse_replay() -> Result<()> {
    let build = |top, local, omit| {
        let mut fields = hybrid_expert_fields();
        fields.extend(msa_fields(top, local));
        fields.push(("expert_gating_func", Value::U32(2)));
        reload_fixture(MINIMAX_M3, 3, fields, omit)
    };
    let sparse = build(1, 1, "-")?;
    let full = build(8, 1, "-")?;
    let tokens = [2, 3, 7, 9, 10, 12, 11];
    assert_eq!(sparse.logits(&tokens, false)?, full.logits(&tokens, false)?);
    assert_eq!(
        sparse.logits(&tokens[..2], true)?,
        full.logits(&tokens[..2], true)?
    );
    let expected = sparse.logits(&tokens, true)?;
    assert_ne!(expected, full.logits(&tokens, true)?);
    let mut s = sparse.session(true)?;
    s.extend(&tokens)?;
    s.truncate(3);
    assert_eq!(s.extend(&tokens[3..])?, expected);
    assert!(build(0, 1, "-").is_err());
    assert!(build(1, 1, "blk.1.indexer.k_proj.weight").is_err());
    Ok(())
}

#[test]
fn afmoe_gates_and_windows() -> Result<()> {
    let run = |mode, window, omit| {
        let mut fields = hybrid_expert_fields();
        fields.push(("attention.sliding_window", Value::U32(window)));
        if let Some(gate) = mode {
            fields.push(("expert_gating_func", Value::U32(gate)));
        }
        reload_fixture(AFMOE, 4, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let a = run(None, 2, "-")?;
    assert_eq!(a, run(Some(2), 2, "-")?);
    assert_ne!(a, run(Some(1), 2, "-")?);
    assert_ne!(a, run(None, 0, "-")?);
    for key in [
        "blk.0.attn_gate.weight",
        "blk.3.attn_q_norm.weight",
        "blk.2.post_ffw_norm.weight",
        "blk.1.exp_probs_b.bias",
    ] {
        assert!(run(None, 2, key).is_err());
    }
    Ok(())
}

fn interleaved_fields(arch: Arch) -> Vec<(&'static str, Value<'static>)> {
    let mut fields = vec![
        ("attention.sliding_window", Value::U32(2)),
        (
            "attention.sliding_window_pattern",
            Value::Array(4, [1, 0, 1, 0].into_iter().map(Value::U32).collect()),
        ),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
    ];
    if arch == STEP35 {
        fields.extend([
            ("expert_shared_feed_forward_length", Value::U32(24)),
            ("expert_weights_norm", Value::Bool(true)),
        ]);
    } else {
        fields.extend([
            ("attention.value_length", Value::U32(6)),
            ("attention.value_scale", Value::F32(0.75)),
        ]);
    }
    fields
}

#[test]
fn mimo_value_geometry() -> Result<()> {
    let run = |width, scale, omit| {
        let mut fields = interleaved_fields(MIMO2);
        fields.retain(|(k, _)| !matches!(*k, "attention.value_length" | "attention.value_scale"));
        fields.extend([
            ("attention.value_length", Value::U32(width)),
            ("attention.value_scale", Value::F32(scale)),
        ]);
        reload_fixture(MIMO2, 4, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let base = run(6, 1., "-")?;
    assert_eq!(base, run(6, 0., "-")?);
    assert_ne!(base, run(6, 0.25, "-")?);
    assert_ne!(base, run(6, 1., "blk.0.attn_sinks.weight")?);
    assert!(run(8, 1., "-").is_err());
    assert!(run(6, f32::NAN, "-").is_err());
    Ok(())
}

#[test]
fn step35_head_gates() -> Result<()> {
    let run = |extra: Vec<(&'static str, Value<'static>)>, omit| {
        let mut fields = interleaved_fields(STEP35);
        fields.extend(extra);
        reload_fixture(STEP35, 4, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let base = run(vec![], "-")?;
    assert_eq!(base, run(vec![("expert_gating_func", Value::U32(2))], "-")?);
    assert_ne!(base, run(vec![], "blk.0.attn_gate.weight")?);
    assert_ne!(
        base,
        run(vec![("rope.dimension_count_swa", Value::U32(4))], "-")?
    );
    assert_ne!(
        base,
        run(vec![("swiglu_clamp_exp", Value::F32(0.01))], "-")?
    );
    assert!(run(vec![], "blk.1.ffn_up_shexp.weight").is_err());
    assert!(run(vec![("nextn_predict_layers", Value::U32(1))], "-").is_err());
    Ok(())
}

fn windowed_moe(arch: Arch, layers: u32, extra: Vec<(&str, Value<'_>)>) -> Result<Model> {
    let mut fields = vec![
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
    ];
    if arch == LAGUNA {
        fields.extend([
            ("leading_dense_block_count", Value::U32(1)),
            ("expert_shared_feed_forward_length", Value::U32(40)),
        ]);
    }
    fields.extend(extra);
    reload_fixture(arch, layers, fields, "-")
}

#[test]
fn windowed_yarn() -> Result<()> {
    for arch in [LAGUNA, MELLUM] {
        let run = |pattern: Vec<u32>, factor: f32| {
            let mut fields = vec![
                ("attention.sliding_window", Value::U32(8)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(4, pattern.into_iter().map(Value::U32).collect()),
                ),
            ];
            if factor != 0. {
                fields.extend([
                    ("rope.scaling.type", Value::Bytes(b"yarn")),
                    ("rope.scaling.factor", Value::F32(factor)),
                ]);
            }
            windowed_moe(arch, 4, fields)?.logits(&[2, 3, 7, 9], false)
        };
        assert_eq!(run(vec![1; 4], 0.)?, run(vec![1; 4], 8.)?);
        assert_eq!(run(vec![0; 4], 0.)?, run(vec![0; 4], 1.)?);
        assert_ne!(run(vec![0; 4], 0.)?, run(vec![0; 4], 8.)?);
        assert!(run(vec![0; 4], -2.).is_err());
    }
    Ok(())
}

#[test]
fn laguna_gate_layouts() -> Result<()> {
    for layers in [3, 4] {
        let run = |extra| windowed_moe(LAGUNA, layers, extra)?.logits(&[2, 3, 7, 9], false);
        let base = run(vec![])?;
        assert_eq!(base, run(vec![("expert_gating_func", Value::U32(2))])?);
        assert_ne!(
            base,
            run(vec![("attention.sliding_window", Value::U32(1))])?
        );
        assert!(
            run(vec![
                ("attention.sliding_window", Value::U32(2)),
                ("rope.dimension_count_swa", Value::U32(3))
            ])
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn mellum_router_defaults() -> Result<()> {
    let run = |extra| windowed_moe(MELLUM, 4, extra)?.logits(&[2, 3, 7, 9], false);
    let base = run(vec![])?;
    assert_eq!(
        base,
        run(vec![
            ("expert_gating_func", Value::U32(1)),
            ("expert_weights_norm", Value::Bool(true))
        ])?
    );
    assert_ne!(
        base,
        run(vec![("expert_weights_norm", Value::Bool(false))])?
    );
    assert_ne!(base, run(vec![("expert_gating_func", Value::U32(2))])?);
    assert!(run(vec![("nextn_predict_layers", Value::U32(1))]).is_err());
    Ok(())
}

#[test]
fn cohere_fused_experts() -> Result<()> {
    let mut fields = hybrid_expert_fields();
    fields.extend([
        ("attention.sliding_window", Value::U32(2)),
        ("logit_scale", Value::F32(0.5)),
    ]);
    let mut bytes = vec![];
    fixture(COHERE2MOE, 2, fields, "-")?.save(&mut bytes)?;
    let run = |data: &[u8]| {
        Model::load_from_reader(data, Default::default())?.logits(&[2, 3, 7, 9], false)
    };
    let base = run(&bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    let idx = file
        .tensors
        .iter()
        .position(|t| t.name == "blk.1.ffn_up_exps.weight")
        .unwrap();
    let up = file.tensors.remove(idx);
    let gate = file
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.ffn_gate_exps.weight")
        .unwrap();
    let stride = 16 * 20 * 4;
    let fused: Vec<_> = gate
        .data
        .chunks_exact(stride)
        .zip(up.data.chunks_exact(stride))
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    gate.name = "blk.1.ffn_gate_up_exps.weight";
    gate.dims[1] *= 2;
    gate.data = &fused;
    assert_eq!(base, run(&file.encode()?)?);
    Ok(())
}

#[test]
fn minicpm5_required_gates() -> Result<()> {
    let run = |omit| {
        let mut fields = hybrid_expert_fields();
        fields.push(("expert_weights_scale", Value::F32(1.3)));
        reload_fixture(MINICPM5_MOE, 2, fields, omit)?.logits(&[2, 3, 7], false)
    };
    run("-")?;
    assert!(run("blk.0.attn_gate.weight").is_err());
    assert!(run("blk.1.exp_probs_b.bias").is_err());
    Ok(())
}

fn flint_fields() -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_shared_feed_forward_length", Value::U32(40)),
        ("attention.sliding_window", Value::U32(2)),
        (
            "attention.sliding_window_pattern",
            Value::Array(4, [1, 0, 1, 0].into_iter().map(Value::U32).collect()),
        ),
        (
            "attention.rope_pattern",
            Value::Array(4, [0, 1, 1, 0].into_iter().map(Value::U32).collect()),
        ),
    ]
}

#[test]
fn flint_independent_masks() -> Result<()> {
    let run = |key: &str, mask: Vec<u32>, omit| {
        let mut fields = hybrid_expert_fields();
        fields.retain(|(k, _)| *k != "expert_weights_norm");
        fields.extend(flint_fields());
        for (k, v) in &mut fields {
            if *k == key {
                *v = Value::Array(4, mask.iter().copied().map(Value::U32).collect());
            }
        }
        reload_fixture(FLINT, 4, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let base = run("", vec![], "-")?;
    for key in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
        assert_ne!(base, run(key, vec![0; 4], "-")?);
        assert!(run(key, vec![1; 3], "-").is_err());
        assert!(run(key, vec![2; 4], "-").is_err());
    }
    assert!(run("", vec![], "blk.0.attn_sinks.weight").is_err());
    Ok(())
}

#[test]
fn decision_head() -> Result<()> {
    let build = |omit| {
        reload_fixture(
            VLLM_DECISION2,
            4,
            vec![("attention.layer_norm_epsilon", Value::F32(1e-5))],
            omit,
        )
    };
    let m = build("-")?;
    let ids = [2, 3, 7, 9, 11];
    let scores = m.decision_scores(&ids, 4, &[1, 3], false)?;
    assert_ne!(scores[0], scores[1]);
    assert_eq!(
        m.decision_scores(&ids, 4, &[3, 1], false)?,
        [scores[1], scores[0]]
    );
    for (a, b) in scores
        .iter()
        .zip(m.decision_scores(&ids, 4, &[1, 3], true)?)
    {
        assert!((a - b).abs() < 1e-4);
    }
    assert_ne!(m.decision_scores(&ids, 0, &[1, 3], false)?, scores);
    for ends in [&[][..], &[4], &[5], &[1, 1]] {
        assert!(m.decision_scores(&ids, 4, ends, false).is_err());
    }
    assert!(m.logits(&ids, false).is_err());
    assert!(build("decision.option_mlp.bias").is_err());
    Ok(())
}

#[test]
fn decision_closed_form() -> Result<()> {
    let mut bytes = Vec::new();
    fixture(
        VLLM_DECISION2,
        2,
        vec![("attention.layer_norm_epsilon", Value::F32(1e-5))],
        "-",
    )?
    .save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    // Constant LayerNorm offsets make both projections independent of the backbone.
    // Every projected coordinate is one, with GELU(1) from the option MLP bias.
    let tensors: Vec<_> = file
        .tensors
        .iter()
        .map(|t| {
            let value: f32 = match t.name {
                "decision.option_norm.bias"
                | "decision.query_norm.bias"
                | "decision.option_mlp.bias"
                | "decision.scorer_out.weight" => 1.,
                "decision.key.weight" | "decision.query.weight" => 1. / 16.,
                _ => 0.,
            };
            value.to_le_bytes().repeat(t.data.len() / 4)
        })
        .collect();
    for (t, buf) in file.tensors.iter_mut().zip(&tensors) {
        if t.name.starts_with("decision.") {
            t.data = buf;
        }
    }
    let model = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    let scores = model.decision_scores(&[2, 3, 7], 0, &[1, 2], false)?;
    let expected = 7f32.sqrt() + 7. * 0.8413447;
    for score in scores {
        assert!((score - expected).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn clover_schedule() -> Result<()> {
    let run = |interval, mask: Option<Vec<bool>>, inner, shared: bool| {
        let mut fields = vec![
            ("ssm.conv_kernel", Value::U32(3)),
            ("ssm.inner_size", Value::U32(inner)),
            ("ssm.state_size", Value::U32(4)),
            ("ssm.group_count", Value::U32(2)),
            ("ssm.time_step_rank", Value::U32(4)),
            ("expert_count", Value::U32(4)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(20)),
            ("expert_shared_count", Value::U32(u32::from(shared))),
            ("expert_shared_feed_forward_length", Value::U32(40)),
            ("full_attention_interval", Value::U32(interval)),
        ];
        if let Some(bits) = mask {
            fields.push((
                "attention.recurrent_layers",
                Value::Array(7, bits.into_iter().map(Value::Bool).collect()),
            ));
        }
        let mut bytes = vec![];
        fixture(CLOVER_MOE, 4, fields, "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        if !shared {
            file.tensors.retain(|t| !t.name.ends_with("_shexp.weight"));
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7], false)
    };
    let base = run(4, None, 16, true)?;
    assert_eq!(base, run(0, Some(vec![true, true, true, false]), 16, true)?);
    assert_ne!(base, run(4, None, 16, false)?);
    for interval in [0, 1, 5] {
        assert!(run(interval, None, 16, true).is_err());
    }
    assert!(run(4, None, 15, true).is_err());
    assert!(run(4, Some(vec![true, false]), 16, true).is_err());
    Ok(())
}

#[test]
fn jais_attention_bias() -> Result<()> {
    let run = |bias, omit| {
        reload_fixture(
            JAIS,
            3,
            vec![("attention.max_alibi_bias", Value::F32(bias))],
            omit,
        )?
        .logits(&[1, 2, 3, 4], false)
    };
    assert_ne!(run(0., "-")?, run(8., "-")?);
    assert!(run(-1., "-").is_err());
    assert!(run(8., "blk.0.ffn_gate.bias").is_err());
    Ok(())
}

#[test]
fn pangu_projection_bias() -> Result<()> {
    assert!(reload_fixture(PANGU_EMBED, 2, vec![], "blk.0.attn_output.bias").is_err());
    let mut bytes = vec![];
    fixture(PANGU_EMBED, 2, vec![], "-")?.save(&mut bytes)?;
    let run =
        |data: &[u8]| Model::load_from_reader(data, Default::default())?.logits(&[1, 2, 3], false);
    let base = run(&bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    file.tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_output.bias")
        .unwrap()
        .data = &[0; 64];
    assert_ne!(base, run(&file.encode()?)?);
    Ok(())
}

#[test]
fn diffusion_forward() -> Result<()> {
    for arch in [DREAM, LLADA, LLADA_MOE, RND1] {
        let build = |width, omit| {
            let mut fields = vec![];
            if matches!(arch, LLADA_MOE | RND1) {
                fields.extend([
                    ("expert_count", Value::U32(4)),
                    ("expert_used_count", Value::U32(2)),
                ]);
                if width != 0 {
                    fields.push(("expert_feed_forward_length", Value::U32(width)));
                }
            }
            reload_fixture(arch, 4, fields, omit)
        };
        let m = build(0, "-")?;
        let ids = [1, 3, 7, 9];
        let out = m.diffusion_logits(&ids)?;
        assert_eq!(out.len(), 4);
        assert!(
            out.iter()
                .all(|row| row.len() == 128 && row.iter().all(|v| v.is_finite()))
        );
        assert_ne!(out[0], m.diffusion_logits(&[1, 3, 7, 8])?[0]);
        assert_ne!(out[3], m.diffusion_logits(&[2, 3, 7, 9])?[3]);
        assert_eq!(out, m.diffusion_logits(&ids)?);
        assert!(m.logits(&ids, false).is_err());
        for invalid in [&[][..], &[128], &[0; 129]] {
            assert!(m.diffusion_logits(invalid).is_err());
        }
        if matches!(arch, LLADA_MOE | RND1) {
            assert_eq!(out, build(20, "-")?.diffusion_logits(&ids)?);
            assert!(build(19, "-").is_err());
            assert!(build(20, "blk.0.attn_q_norm.weight").is_err());
        }
    }
    Ok(())
}

#[test]
fn diffusion_rotary_layouts() -> Result<()> {
    let run = |arch, ids: &[usize]| reload_fixture(arch, 2, vec![], "-")?.diffusion_logits(ids);
    // Identical weights agree at position zero, then NEOX and adjacent pairs diverge.
    assert_eq!(run(DREAM, &[1])?, run(LLADA, &[1])?);
    assert_ne!(run(DREAM, &[1, 2, 3])?, run(LLADA, &[1, 2, 3])?);
    for arch in [DREAM, LLADA] {
        assert!(
            reload_fixture(arch, 2, vec![("rope.dimension_count", Value::U32(4))], "-").is_err()
        );
    }
    let mut bytes = vec![];
    fixture(LLADA, 2, vec![], "-")?.save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    let factors = 2f32.to_le_bytes().repeat(4);
    file.tensors.push(Tensor {
        name: "rope_freqs.weight",
        dims: vec![4],
        dtype: 0,
        data: &factors,
    });
    let m = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    assert_eq!(m.diffusion_logits(&[1, 2, 3])?, run(LLADA, &[1, 2, 3])?);
    Ok(())
}

#[test]
fn iterative_diffusion() -> Result<()> {
    use vexa_llama_rs::DiffusionSchedule::{Blocks, Timesteps};
    let mask = 127;
    let prompt = [1, 3];
    for arch in [DREAM, LLADA, LLADA_MOE, RND1] {
        let fields = if matches!(arch, LLADA_MOE | RND1) {
            vec![
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
            ]
        } else {
            vec![]
        };
        let model = reload_fixture(arch, 2, fields, "-")?;
        let run = |schedule, scale| model.diffusion_generate(&prompt, mask, 6, 4, schedule, scale);
        for schedule in [Blocks(3), Timesteps(0.01)] {
            let ids = run(schedule, 0.5)?;
            assert_eq!(ids.len(), 6);
            assert!(ids.iter().all(|&id| id < mask));
            assert_eq!(ids, run(schedule, 0.5)?);
        }
        let top = |row: &[f32]| {
            row[..mask]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let mut ids = vec![1, 3, mask, mask, mask];
        for i in 2..5 {
            let row = i - usize::from(matches!(arch, DREAM | RND1));
            ids[i] = top(&model.diffusion_logits(&ids)?[row]);
        }
        assert_eq!(
            model.diffusion_generate(&prompt, mask, 3, 3, Blocks(1), 0.)?,
            ids[2..]
        );
        let a = model.diffusion_logits(&[1, 3, mask])?;
        let b = model.diffusion_logits(&[mask; 3])?;
        let i = 2 - usize::from(matches!(arch, DREAM | RND1));
        let guided: Vec<_> = a[i]
            .iter()
            .zip(&b[i])
            .map(|(x, y)| y + 2. * (x - y))
            .collect();
        assert_eq!(
            model.diffusion_generate(&prompt, mask, 1, 1, Blocks(1), 1.)?,
            [top(&guided)]
        );
        for schedule in [
            Blocks(0),
            Blocks(4),
            Blocks(2),
            Timesteps(f32::NAN),
            Timesteps(1.),
        ] {
            assert!(run(schedule, 0.).is_err());
        }
        assert!(run(Blocks(3), -1.).is_err());
        for (id, count, steps) in [
            (1, 1, 1),
            (128, 1, 1),
            (mask, 0, 1),
            (mask, 1, 0),
            (mask, 2, 3),
            (mask, 127, 1),
            (mask, usize::MAX, 1),
        ] {
            assert!(
                model
                    .diffusion_generate(&prompt, id, count, steps, Timesteps(0.), 0.)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn diffusion_shift_override() -> Result<()> {
    use vexa_llama_rs::DiffusionSchedule::Blocks;
    let mut bytes = vec![];
    fixture(LLADA, 2, vec![], "-")?.save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    file.metadata
        .push(("diffusion.shift_logits", Value::Bool(true)));
    let model = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    let logits = model.diffusion_logits(&[1, 3, 127])?;
    let best = logits[1][..127]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(
        model.diffusion_generate(&[1, 3], 127, 1, 1, Blocks(1), 0.)?,
        [best]
    );
    Ok(())
}

#[test]
fn nanbeige_shared_layers() -> Result<()> {
    let build = |loops, skip| {
        reload_fixture(
            NANBEIGE,
            2,
            vec![
                ("num_loops", Value::U32(loops)),
                ("skip_loop_final_norm", Value::Bool(skip)),
            ],
            "-",
        )
    };
    let ids = [1, 3, 7, 9];
    let shared = build(2, true)?;
    let base = shared.logits(&ids, false)?;
    assert_ne!(base, build(2, false)?.logits(&ids, false)?);
    assert_ne!(base, build(1, true)?.logits(&ids, false)?);
    for n in [0, 257, u32::MAX] {
        assert!(build(n, true).is_err());
    }
    // Explicitly duplicate the first two layers as a four-layer reference.
    let mut bytes = vec![];
    fixture(NANBEIGE, 4, vec![], "-")?.save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    let source: std::collections::HashMap<_, _> =
        file.tensors.iter().map(|t| (t.name, t.data)).collect();
    for t in &mut file.tensors {
        for (dst, src) in [("blk.2.", "blk.0."), ("blk.3.", "blk.1.")] {
            if let Some(key) = t.name.strip_prefix(dst) {
                t.data = source[format!("{src}{key}").as_str()];
            }
        }
    }
    let unrolled = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    assert_eq!(base, unrolled.logits(&ids, false)?);
    let mut s = shared.session(false)?;
    s.extend(&ids)?;
    s.truncate(2);
    assert_eq!(s.extend(&ids[2..])?, base);
    Ok(())
}

#[test]
fn maincoder_rotary_norm() -> Result<()> {
    let run = |omit| reload_fixture(MAINCODER, 2, vec![], omit)?.logits(&[1, 2, 3], false);
    run("-")?;
    for key in ["blk.0.attn_q_norm.weight", "blk.1.attn_k_norm.weight"] {
        assert!(run(key).is_err());
    }
    assert!(
        reload_fixture(
            MAINCODER,
            2,
            vec![("rope.dimension_count", Value::U32(4))],
            "-"
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn chameleon_text_head() -> Result<()> {
    let run = |swin, bias| {
        let mut bytes = vec![];
        fixture(CHAMELEON, 2, vec![("swin_norm", Value::Bool(swin))], "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let shift = 0.25f32.to_le_bytes().repeat(16);
        if bias {
            file.tensors.push(Tensor {
                name: "blk.0.attn_q_norm.bias",
                dims: vec![8, 2],
                dtype: 0,
                data: &shift,
            });
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[1, 2, 3], false)
    };
    let base = run(false, false)?;
    assert!(base[..4].iter().all(|x| *x > f32::MIN));
    assert!(base[4..].iter().all(|x| *x == f32::MIN));
    assert_ne!(base, run(true, false)?);
    assert_ne!(base, run(false, true)?);
    Ok(())
}

#[test]
fn talkie_embedding_skip() -> Result<()> {
    let run = |scale, zero: &str| {
        let mut bytes = vec![];
        fixture(TALKIE, 2, vec![("logit_scale", Value::F32(scale))], "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let zeros = [0u8; 8];
        if !zero.is_empty() {
            let t = file.tensors.iter_mut().find(|t| t.name == zero).unwrap();
            t.data = &zeros[..t.data.len()];
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[1, 2, 3], false)
    };
    let base = run(1., "")?;
    assert_ne!(base, run(1., "blk.0.layer_output_scale.weight")?);
    assert_ne!(base, run(1., "blk.0.attn_q_norm.weight")?);
    for (x, y) in base.iter().zip(run(0.5, "")?) {
        assert_eq!(x * 0.5, y);
    }
    Ok(())
}

#[test]
fn plm_projection() -> Result<()> {
    let run = |rank, value, rot, omit| {
        reload_fixture(
            PLM,
            4,
            vec![
                ("attention.kv_lora_rank", Value::U32(rank)),
                ("attention.value_length", Value::U32(value)),
                ("rope.dimension_count", Value::U32(rot)),
            ],
            omit,
        )?
        .logits(&[2, 3, 7], false)
    };
    assert!(run(6, 5, 4, "-")?.iter().all(|v| v.is_finite()));
    assert!(run(5, 5, 4, "-").is_err());
    assert!(run(6, 6, 4, "-").is_err());
    assert!(run(6, 5, 8, "-").is_err());
    assert!(run(6, 5, 4, "blk.0.attn_q.weight").is_err());
    Ok(())
}

fn maple_fields(mask: Vec<u32>, limit: f32) -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        (
            "expert_feed_forward_length",
            Value::Array(4, (0..4).map(|_| Value::U32(20)).collect()),
        ),
        ("attention.sliding_window", Value::U32(2)),
        (
            "attention.sliding_window_pattern",
            Value::Array(4, mask.into_iter().map(Value::U32).collect()),
        ),
        (
            "swiglu_clamp_exp",
            Value::Array(6, (0..4).map(|_| Value::F32(limit)).collect()),
        ),
    ]
}
#[test]
fn maple_local_attention() -> Result<()> {
    let run = |mask, limit| {
        reload_fixture(MAPLE, 4, maple_fields(mask, limit), "-")?.logits(&[2, 3, 7, 9], false)
    };
    let mixed = run(vec![1, 0, 1, 0], 0.5)?;
    assert_ne!(mixed, run(vec![0; 4], 0.5)?);
    assert_ne!(mixed, run(vec![1; 4], 0.5)?);
    assert_ne!(mixed, run(vec![1, 0, 1, 0], 0.)?);
    assert!(run(vec![1; 3], 0.).is_err());
    assert!(run(vec![2; 4], 0.).is_err());
    assert!(run(vec![1; 4], f32::NAN).is_err());
    Ok(())
}

fn bienenelfe_fields(shared: u32, gating: u32, norm: bool) -> Vec<(&'static str, Value<'static>)> {
    let mut fields = maple_fields(vec![1, 0, 1, 0], 0.);
    fields.retain(|(k, _)| *k != "swiglu_clamp_exp");
    fields.extend([
        ("expert_shared_count", Value::U32(shared)),
        ("expert_shared_feed_forward_length", Value::U32(32)),
        ("expert_gating_func", Value::U32(gating)),
        ("expert_weights_norm", Value::Bool(norm)),
    ]);
    fields
}

#[test]
fn bienenelfe_routing() -> Result<()> {
    let run = |arch, shared, gating, norm, bias: [f32; 4]| {
        let mut bytes = vec![];
        fixture(arch, 4, bienenelfe_fields(shared, gating, norm), "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let values: Vec<_> = bias.into_iter().flat_map(f32::to_le_bytes).collect();
        file.tensors
            .iter_mut()
            .find(|t| t.name == "blk.1.exp_probs_b.bias")
            .unwrap()
            .data = &values;
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7, 9], false)
    };
    let bias = [100., 80., 0., 0.];
    let a = run(BIENENELFE1, 1, 2, true, bias)?;
    assert_eq!(a, run(KOLIBRI1, 1, 2, true, bias)?);
    assert_eq!(a, run(BIENENELFE1, 1, 2, true, [200., 90., 0., 0.])?);
    assert_ne!(a, run(BIENENELFE1, 1, 2, true, [0., 0., 100., 80.])?);
    assert_ne!(a, run(KOLIBRI1, 1, 1, true, bias)?);
    assert_ne!(a, run(KOLIBRI1, 1, 2, false, bias)?);
    assert!(run(KOLIBRI1, 2, 2, true, bias).is_err());
    assert!(run(BIENENELFE1, 1, 3, true, bias).is_err());
    Ok(())
}

fn domyn_fields(rot: u32, window: u32, mask: Vec<u32>) -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("attention.sliding_window", Value::U32(window)),
        (
            "attention.sliding_window_pattern",
            Value::Array(4, [1, 0, 1, 0].into_iter().map(Value::U32).collect()),
        ),
        (
            "attention.rope_pattern",
            Value::Array(4, mask.into_iter().map(Value::U32).collect()),
        ),
        ("attention.key_length_swa", Value::U32(6)),
        ("attention.value_length_swa", Value::U32(6)),
        ("rope.dimension_count_swa", Value::U32(rot)),
    ]
}
#[test]
fn domyn_independent_masks() -> Result<()> {
    let run = |rot, window, mask| {
        reload_fixture(DOMYN_EDGE, 4, domyn_fields(rot, window, mask), "-")?
            .logits(&[2, 3, 7, 9], false)
    };
    let mixed = run(4, 2, vec![1, 0, 0, 1])?;
    assert_ne!(mixed, run(4, 2, vec![0, 0, 0, 1])?);
    assert_ne!(mixed, run(4, 2, vec![1, 0, 0, 0])?);
    assert_ne!(mixed, run(4, 4, vec![1, 0, 0, 1])?);
    assert_ne!(mixed, run(6, 2, vec![1, 0, 0, 1])?);
    for rot in [0, 3, 8] {
        assert!(run(rot, 2, vec![1; 4]).is_err());
    }
    assert!(run(4, 0, vec![1; 4]).is_err());
    assert!(run(4, 2, vec![1; 3]).is_err());
    assert!(run(4, 2, vec![2; 4]).is_err());
    Ok(())
}

fn maion_fields(step: u32, latent: u32, active: u32) -> Vec<(&'static str, Value<'static>)> {
    let mut fields = maple_fields(vec![1, 0, 0, 1], 0.);
    fields.retain(|(k, _)| {
        !matches!(
            *k,
            "swiglu_clamp_exp" | "expert_used_count" | "expert_feed_forward_length"
        )
    });
    fields.extend([
        ("interleave_moe_layer_step", Value::U32(step)),
        ("moe_latent_size", Value::U32(latent)),
        (
            "expert_used_count",
            Value::Array(4, [0, 1, 0, active].into_iter().map(Value::U32).collect()),
        ),
        (
            "expert_feed_forward_length",
            Value::Array(4, [0, 20, 0, 20].into_iter().map(Value::U32).collect()),
        ),
    ]);
    fields
}

#[test]
fn maion_latent_routing() -> Result<()> {
    let run = |step, latent, active, omit| {
        reload_fixture(MAION_CODER, 4, maion_fields(step, latent, active), omit)?
            .logits(&[2, 3, 7, 9], false)
    };
    assert_ne!(run(2, 6, 2, "-")?, run(2, 6, 1, "-")?);
    for (step, latent, active) in [
        (0, 6, 2),
        (3, 6, 2),
        (2, 0, 2),
        (2, 8, 2),
        (2, 6, 0),
        (2, 6, 5),
    ] {
        assert!(run(step, latent, active, "-").is_err());
    }
    for key in [
        "blk.1.ffn_latent_down.weight",
        "blk.3.ffn_latent_up.weight",
        "blk.0.ffn_gate.weight",
        "blk.1.ffn_gate_inp.weight",
    ] {
        assert!(run(2, 6, 2, key).is_err());
    }
    Ok(())
}

fn ergo_fields(lead: u32, gate: u32) -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("leading_dense_block_count", Value::U32(lead)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
        ("expert_shared_feed_forward_length", Value::U32(32)),
        ("expert_gating_func", Value::U32(gate)),
        ("expert_weights_scale", Value::F32(1.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("attention.sliding_window", Value::U32(2)),
    ]
}
#[test]
fn ergo_expert_norms() -> Result<()> {
    let run = |lead, gate, zero: &str, period: Option<u32>| {
        let mut fields = ergo_fields(lead, gate);
        if let Some(n) = period {
            fields.push(("attention.sliding_window_pattern", Value::U32(n)));
        }
        let mut bytes = vec![];
        fixture(ERGO, 4, fields, "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let zeros;
        if !zero.is_empty() {
            let tensor = file.tensors.iter_mut().find(|t| t.name == zero).unwrap();
            zeros = vec![0; tensor.data.len()];
            tensor.data = &zeros;
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .logits(&[2, 3, 7, 9], false)
    };
    let a = run(1, 0, "", None)?;
    assert_eq!(a, run(1, 2, "", Some(4))?);
    assert_ne!(a, run(1, 1, "", None)?);
    assert_ne!(a, run(1, 0, "", Some(2))?);
    for name in [
        "attn_resid_scale",
        "ffn_resid_scale",
        "ffn_post_exp_norm",
        "ffn_post_shexp_norm",
    ] {
        assert_ne!(a, run(1, 0, &format!("blk.2.{name}.weight"), None)?);
    }
    assert!(run(5, 0, "", None).is_err());
    assert!(run(2, 0, "", None).is_err());
    Ok(())
}

fn spark_fields(mask: Vec<u32>, window: u32, base: f32) -> Vec<(&'static str, Value<'static>)> {
    vec![
        (
            "attention.sliding_window_pattern",
            Value::Array(4, mask.into_iter().map(Value::U32).collect()),
        ),
        ("attention.sliding_window", Value::U32(window)),
        ("rope.freq_base_swa", Value::F32(base)),
    ]
}
#[test]
fn spark_head_gates() -> Result<()> {
    let run = |mask, window, base, omit| {
        reload_fixture(SPARK2_5, 4, spark_fields(mask, window, base), omit)?
            .logits(&[2, 3, 7, 9], false)
    };
    let mixed = run(vec![1, 0, 1, 0], 2, 500., "-")?;
    assert_ne!(mixed, run(vec![1, 0, 1, 0], 4, 500., "-")?);
    assert_ne!(mixed, run(vec![1, 0, 1, 0], 2, 10000., "-")?);
    assert_eq!(
        run(vec![0; 4], 2, 500., "-")?,
        run(vec![0; 4], 4, 10000., "-")?
    );
    assert!(run(vec![1; 3], 2, 500., "-").is_err());
    assert!(run(vec![2; 4], 2, 500., "-").is_err());
    assert!(run(vec![1; 4], 0, 500., "-").is_err());
    assert!(run(vec![1; 4], 2, 500., "blk.1.attn_gate.weight").is_err());
    Ok(())
}
#[test]
fn mistral4_latent_attention() -> Result<()> {
    let run = |arch, omit| {
        reload_fixture(arch, 4, latent_fields(arch), omit)?.logits(&[2, 3, 7, 9], false)
    };
    assert_eq!(run(MISTRAL4, "-")?, run(DEEPSEEK2, "-")?);
    for name in [
        "blk.1.attn_k_b.weight",
        "blk.2.attn_v_b.weight",
        "blk.0.attn_kv_a_norm.weight",
    ] {
        assert!(run(MISTRAL4, name).is_err());
    }
    Ok(())
}

#[test]
fn hunyuan_vl_text_positions() -> Result<()> {
    let run = |arch, alpha, sections: Vec<u32>, experts, omit| {
        let mut fields = vec![
            ("rope.scaling.alpha", Value::F32(alpha)),
            ("expert_count", Value::U32(experts)),
            ("expert_used_count", Value::U32(experts)),
        ];
        if !sections.is_empty() {
            fields.push((
                "rope.dimension_sections",
                Value::Array(4, sections.into_iter().map(Value::U32).collect()),
            ));
        }
        reload_fixture(arch, 4, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let dense = run(HUNYUAN_DENSE, 8., vec![], 0, "-")?;
    assert_eq!(dense, run(HUNYUAN_VL, 8., vec![2, 1, 1, 0], 1, "-")?);
    assert_eq!(dense, run(HUNYUAN_VL, 8., vec![], 0, "-")?);
    let plain = run(HUNYUAN_VL, 0., vec![], 0, "-")?;
    assert_eq!(plain, run(HUNYUAN_VL, 1., vec![2, 1, 1, 0], 0, "-")?);
    let fourth = run(HUNYUAN_VL, 1., vec![1; 4], 0, "-")?;
    assert_ne!(plain, fourth);
    assert_eq!(fourth, run(HUNYUAN_VL, 1., vec![2, 1, 0, 1], 0, "-")?);
    assert_ne!(plain, dense);
    for sections in [vec![1; 3], vec![3; 4]] {
        assert!(run(HUNYUAN_VL, 1., sections, 0, "-").is_err());
    }
    assert!(run(HUNYUAN_VL, 1., vec![], 2, "-").is_err());
    assert!(run(HUNYUAN_VL, 1., vec![], 0, "blk.1.attn_k_norm.weight").is_err());
    Ok(())
}

#[test]
fn rnd1_normalizes_selected_experts() -> Result<()> {
    // With uniform routing and identical experts, increasing top-k must
    // preserve the output. Fix the expert width independently of top-k.
    let run = |active| {
        let fields = vec![
            ("expert_count", Value::U32(4)),
            ("expert_used_count", Value::U32(active)),
            ("expert_feed_forward_length", Value::U32(20)),
        ];
        let mut bytes = vec![];
        fixture(RND1, 2, fields, "-")?.save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let copies: Vec<_> = file
            .tensors
            .iter()
            .map(|t| {
                if t.name.ends_with("ffn_gate_inp.weight") {
                    Some(vec![0; t.data.len()])
                } else if t.name.ends_with("_exps.weight") {
                    Some(t.data[..t.data.len() / 4].repeat(4))
                } else {
                    None
                }
            })
            .collect();
        for (tensor, data) in file.tensors.iter_mut().zip(&copies) {
            if let Some(row) = data {
                tensor.data = row;
            }
        }
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())?
            .diffusion_logits(&[1, 3, 7, 9])
    };
    let one = run(1)?;
    assert_eq!(one, run(2)?);
    assert_eq!(one, run(4)?);
    assert!(run(0).is_err());
    assert!(run(5).is_err());
    Ok(())
}

#[test]
fn rnd1_unshifted_override() -> Result<()> {
    use vexa_llama_rs::DiffusionSchedule::Blocks;
    let fields = vec![
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
    ];
    let mut bytes = vec![];
    fixture(RND1, 2, fields, "-")?.save(&mut bytes)?;
    let mut file = gguf::Model::parse(&bytes)?;
    file.metadata
        .push(("diffusion.shift_logits", Value::Bool(false)));
    let model = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    let logits = model.diffusion_logits(&[1, 3, 127])?;
    let best = logits[2][..127]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(
        model.diffusion_generate(&[1, 3], 127, 1, 1, Blocks(1), 0.)?,
        [best]
    );
    Ok(())
}

#[test]
fn cogvlm_visual_experts() -> Result<()> {
    use vexa_llama_rs::{BatchExt, Context, Input};
    let mut bytes = vec![];
    fixture(COGVLM, 4, vec![], "-")?.save(&mut bytes)?;
    let model = Model::load_from_reader(bytes.as_slice(), Default::default())?;
    let mut file = gguf::Model::parse(&bytes)?;
    let row = file
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .unwrap()
        .data[..64]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let mut ctx = Context::new(&model, Default::default())?;
    let mut batch = BatchExt::prompt(&[0], 0);
    batch.rows[0].input = Input::Embedding(row);
    ctx.process(&batch)?;
    let visual = ctx.logits(0).unwrap().to_vec();
    assert_ne!(visual, model.logits(&[0], false)?);
    let state = ctx.state_get()?;
    let next = BatchExt::prompt(&[7], 0);
    ctx.process(&next)?;
    let expected = ctx.logits(0).unwrap().to_vec();
    ctx.state_set(&state)?;
    ctx.process(&next)?;
    assert_eq!(ctx.logits(0).unwrap(), expected);
    // Copy all visual projections to the language branch. Identical
    // input vectors must now produce the visual logits through token 0.
    for i in 0..4 {
        for (text, vis) in [
            ("attn_qkv", "vis_attn_qkv"),
            ("attn_output", "vis_attn_output"),
            ("ffn_up", "vis_up"),
            ("ffn_gate", "vis_gate"),
            ("ffn_down", "vis_down"),
        ] {
            let data = file
                .tensors
                .iter()
                .find(|t| t.name == format!("blk.{i}.{vis}.weight"))
                .unwrap()
                .data;
            file.tensors
                .iter_mut()
                .find(|t| t.name == format!("blk.{i}.{text}.weight"))
                .unwrap()
                .data = data;
        }
    }
    let mirrored = Model::load_from_reader(file.encode()?.as_slice(), Default::default())?;
    assert_eq!(visual, mirrored.logits(&[0], false)?);
    assert!(reload_fixture(COGVLM, 4, vec![], "blk.1.vis_down.weight").is_err());
    Ok(())
}

#[test]
fn plamo3_window_schedule() -> Result<()> {
    let run = |window, value, mask: Option<Value<'static>>, omit| {
        let mut fields = vec![
            ("attention.sliding_window", Value::U32(window)),
            ("attention.value_length", Value::U32(value)),
        ];
        if let Some(mask) = mask {
            fields.push(("attention.sliding_window_pattern", mask));
        }
        reload_fixture(PLAMO3, 8, fields, omit)?.logits(&[2, 3, 7, 9], false)
    };
    let mask = |v: Vec<u32>| Some(Value::Array(4, v.into_iter().map(Value::U32).collect()));
    let a = run(2, 6, None, "-")?;
    assert_eq!(a, run(2, 6, mask(vec![1, 1, 1, 1, 1, 1, 1, 0]), "-")?);
    assert_ne!(a, run(2, 6, Some(Value::U32(2)), "-")?);
    assert_eq!(run(0, 6, None, "-")?, run(2, 6, mask(vec![0; 8]), "-")?);
    assert!(run(2, 8, None, "-").is_err());
    assert!(run(2, 6, mask(vec![1; 7]), "-").is_err());
    assert!(run(2, 6, None, "blk.1.post_ffw_norm").is_err());
    Ok(())
}

#[test]
fn moshi_input_only_tokens() -> Result<()> {
    use vexa_llama_rs::{BatchExt, Context, Input};
    let load = |rows: usize, window| {
        let mut bytes = vec![];
        fixture(
            MOSHI,
            2,
            vec![("attention.sliding_window", Value::U32(window))],
            "-",
        )?
        .save(&mut bytes)?;
        let mut file = gguf::Model::parse(&bytes)?;
        let head = file
            .tensors
            .iter_mut()
            .find(|t| t.name == "output.weight")
            .unwrap();
        let mut data = head.data.to_vec();
        data.resize(rows * 16 * 4, 0);
        head.dims[1] = rows as u64;
        head.data = &data;
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())
    };
    let small = load(124, 2)?;
    let full = load(128, 2)?;
    let ids = [1, 3, 7, 127];
    let expected = full.logits(&ids, false)?;
    for flash in [false, true] {
        let scores = small.logits(&ids, flash)?;
        assert_eq!(scores.len(), 128);
        assert!(
            scores[..124]
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
        assert_eq!(scores[124..], [f32::NEG_INFINITY; 4]);
        assert!(small.greedy(&ids, 6, flash)?.iter().all(|id| *id < 124));
    }
    let mut ctx = Context::new(&small, Default::default())?;
    let mut batch = BatchExt::prompt(&[0], 0);
    batch.rows[0].input = Input::Embedding(vec![0.25; 16]);
    ctx.process(&batch)?;
    assert_eq!(ctx.logits(0).unwrap()[124..], [f32::NEG_INFINITY; 4]);
    assert!(load(129, 2).is_err());
    assert!(load(128, 0).is_err());
    Ok(())
}

#[test]
fn moshi_window_per_layer() -> Result<()> {
    let run = |window, first| {
        reload_fixture(
            MOSHI,
            2,
            vec![("attention.sliding_window", Value::U32(window))],
            "-",
        )?
        .logits(&[first, 3, 7, 9], false)
    };
    // Two width-two layers can propagate information back two positions.
    assert_eq!(run(2, 1)?, run(2, 2)?);
    assert_ne!(run(4, 1)?, run(4, 2)?);
    Ok(())
}

#[test]
fn moshi_ring_rewind() -> Result<()> {
    let model = reload_fixture(
        MOSHI,
        2,
        vec![("attention.sliding_window", Value::U32(3))],
        "-",
    )?;
    let ids: Vec<_> = (0..60).map(|i| (i * 17 + 2) % 128).collect();
    for flash in [false, true] {
        let mut s = model.session(flash)?;
        for (i, &id) in ids.iter().enumerate() {
            let scores = s.decode(id)?;
            assert_eq!(s.len(), i + 1);
            assert_eq!(s.cached_rows(), (i + 1).min(3));
            if i >= 4 {
                // Two local layers see at most five consecutive inputs.
                let short = model.logits(&ids[i - 4..=i], flash)?;
                assert!(scores.iter().zip(short).all(|(a, b)| (a - b).abs() < 2e-5));
            }
        }
        s.truncate(19);
        assert_eq!(s.len(), 19);
        assert_eq!(s.cached_rows(), 0);
        assert_eq!(s.decode(ids[19])?, model.logits(&ids[..20], flash)?);
        assert!(s.extend(&[1, 2, 3, 4, 128]).is_err());
        assert_eq!(s.len(), 20);
        assert_eq!(s.decode(ids[20])?, model.logits(&ids[..21], flash)?);
        s.truncate(0);
        assert!(s.is_empty());
        assert_eq!(s.decode(1)?, model.logits(&[1], flash)?);
    }
    Ok(())
}

#[test]
fn moshi_ring_frame_rollback() -> Result<()> {
    use vexa_llama_rs::{BatchExt, Context, Input};
    let model = reload_fixture(
        MOSHI,
        2,
        vec![("attention.sliding_window", Value::U32(2))],
        "-",
    )?;
    let mut batch = BatchExt::prompt(&[1, 2, 3, 4, 5], 0);
    for (row, pos) in batch.rows.iter_mut().zip([0, 5, 5, 5, 6]) {
        row.position = Some(pos);
    }
    batch.rows[3].input = Input::Embedding(vec![0.3; 16]);
    let run = |rollback: bool| -> Result<Vec<f32>> {
        let mut c = Context::new(&model, Default::default())?;
        c.process(&batch)?;
        if rollback {
            assert!(c.process(&BatchExt::prompt(&[7, 8, 9, 128], 0)).is_err());
        }
        c.process(&BatchExt::prompt(&[10], 0))?;
        Ok(c.logits(0).unwrap().to_vec())
    };
    assert_eq!(run(false)?, run(true)?);
    Ok(())
}

#[test]
fn spark_mixed_cache() -> Result<()> {
    for mask in [vec![0, 1, 0, 1], vec![1, 0, 1, 0], vec![0; 4]] {
        let model = reload_fixture(SPARK2_5, 4, spark_fields(mask.clone(), 3, 500.), "-")?;
        let ids: Vec<_> = (0..35).map(|i| (i * 7 + 1) % 128).collect();
        for flash in [false, true] {
            let mut s = model.session(flash)?;
            for &id in &ids {
                s.decode(id)?;
                for (i, &local) in mask.iter().enumerate() {
                    let expected = if local == 1 { s.len().min(3) } else { s.len() };
                    assert_eq!(s.cached_rows_for_layer(i), Some(expected));
                }
                assert_eq!(s.cached_rows_for_layer(4), None);
            }
            s.truncate(11);
            assert_eq!(
                s.decode(9)?,
                model.logits(&[&ids[..11], &[9]].concat(), flash)?
            );
            assert!(s.extend(&[4, 5, 6, 128]).is_err());
            assert_eq!(s.len(), 12);
            assert_eq!(
                s.decode(7)?,
                model.logits(&[&ids[..11], &[9, 7]].concat(), flash)?
            );
        }
    }
    Ok(())
}

fn gemma4_fields() -> Vec<(&'static str, Value<'static>)> {
    vec![
        ("attention.key_length_swa", Value::U32(4)),
        ("attention.value_length_swa", Value::U32(4)),
        ("attention.sliding_window", Value::U32(2)),
        ("attention.shared_kv_layers", Value::U32(2)),
        (
            "attention.sliding_window_pattern",
            Value::Array(7, (0..4).map(|i| Value::Bool(i % 2 == 0)).collect()),
        ),
        ("embedding_length_per_layer_input", Value::U32(4)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
    ]
}

#[test]
fn gemma_cache_owners() -> Result<()> {
    for arch in [GEMMA2, GEMMA3, GEMMA4] {
        let fields = if arch == GEMMA4 {
            gemma4_fields()
        } else {
            vec![("attention.sliding_window", Value::U32(2))]
        };
        let m = reload_fixture(arch, 4, fields, "-")?;
        for flash in [false, true] {
            let mut s = m.session(flash)?;
            for id in 1..=16 {
                s.decode(id)?;
                assert_eq!(s.cache_owner(4), None);
                if arch == GEMMA4 {
                    assert_eq!(s.total_cached_rows(), id + id.min(2));
                }
                for i in 0..4 {
                    let owner = if arch == GEMMA4 { i % 2 } else { i };
                    assert_eq!(s.cache_owner(i), Some(owner));
                    let local = arch == GEMMA3 || i % 2 == 0;
                    assert_eq!(
                        s.cached_rows_for_layer(i),
                        Some(if local { id.min(2) } else { id })
                    );
                }
                if id == 2 {
                    s.truncate(1);
                    assert_eq!(s.cached_rows_for_layer(2), Some(1));
                    s.decode(2)?;
                }
            }
            s.truncate(6);
            assert_eq!(s.decode(10)?, m.logits(&[1, 2, 3, 4, 5, 6, 10], flash)?);
            assert!(s.extend(&[8, 9, 128]).is_err());
            assert_eq!(s.decode(11)?, m.logits(&[1, 2, 3, 4, 5, 6, 10, 11], flash)?);
        }
    }
    Ok(())
}

#[test]
fn windowed_expert_cache() -> Result<()> {
    for arch in [FLINT, GRANITE_SWA, OPENAI_MOE, MIMO2, STEP35] {
        let fields = match arch {
            FLINT => {
                let mut fields = hybrid_expert_fields();
                fields.retain(|(k, _)| *k != "expert_weights_norm");
                fields.extend(flint_fields());
                fields
            }
            GRANITE_SWA => vec![
                ("logit_scale", Value::F32(1.)),
                ("attention.sliding_window", Value::U32(2)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(4, [1, 0, 1, 0].into_iter().map(Value::U32).collect()),
                ),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_shared_feed_forward_length", Value::U32(12)),
            ],
            OPENAI_MOE => vec![
                ("attention.sliding_window", Value::U32(2)),
                ("expert_count", Value::U32(4)),
                ("expert_used_count", Value::U32(2)),
                ("expert_feed_forward_length", Value::U32(20)),
            ],
            _ => interleaved_fields(arch),
        };
        let model = reload_fixture(arch, 4, fields, "-")?;
        let ids: Vec<_> = (0..23).map(|i| (i * 13 + 1) % 128).collect();
        let mut reference: Vec<Vec<f32>> = Vec::new();
        for flash in [false, true] {
            let mut session = model.session(flash)?;
            for &id in &ids {
                let logits = session.decode(id)?;
                assert!(logits.iter().all(|v| v.is_finite()));
                if flash {
                    assert!(
                        logits
                            .iter()
                            .zip(&reference[session.len() - 1])
                            .all(|(a, b)| (a - b).abs() < 1e-5)
                    );
                } else {
                    reference.push(logits);
                }
                let n = session.len();
                for i in 0..4 {
                    let rows = if i % 2 == 0 { n.min(2) } else { n };
                    assert_eq!(
                        session.cached_rows_for_layer(i),
                        Some(rows),
                        "{arch:?} layer {i}"
                    );
                }
                assert_eq!(session.total_cached_rows(), 2 * (n + n.min(2)));
            }
            session.truncate(8);
            assert_eq!(session.decode(ids[8])?, model.logits(&ids[..9], flash)?);
            assert!(session.extend(&[4, 5, 6, 128]).is_err());
            assert_eq!(session.len(), 9);
            assert_eq!(session.decode(ids[9])?, model.logits(&ids[..10], flash)?);
        }
    }
    Ok(())
}

#[test]
fn liquid_cache() -> Result<()> {
    for arch in [LFM2, LFM2MOE, LFM3] {
        let mut fields = liquid_fields(arch);
        if arch == LFM2 {
            fields.push(("attention.sliding_window", Value::U32(3)));
        }
        let m = reload_fixture(arch, 4, fields, "-")?;
        let ids: Vec<_> = (0..35).map(|i| (i * 17 + 2) % 128).collect();
        for flash in [false, true] {
            let mut s = m.session(flash)?;
            for &id in &ids {
                s.decode(id)?;
                let n = s.len();
                let mut expected = [n.min(2), n, n.min(2), n];
                if arch == LFM2 {
                    expected[1] = n.min(3);
                    expected[3] = n.min(3);
                }
                if arch == LFM3 {
                    expected[1] = n.min(2);
                }
                for (i, count) in expected.into_iter().enumerate() {
                    assert_eq!(
                        s.cached_rows_for_layer(i),
                        Some(count),
                        "{arch:?} layer {i}"
                    );
                }
            }
            s.truncate(11);
            assert_eq!(s.decode(ids[11])?, m.logits(&ids[..12], flash)?);
            assert!(s.extend(&[1, 2, 3, 128]).is_err());
            assert_eq!(s.decode(ids[12])?, m.logits(&ids[..13], flash)?);
        }
    }
    Ok(())
}

#[test]
fn liquid_cache_position_gaps() -> Result<()> {
    use vexa_llama_rs::{BatchExt, Context, Input};
    let model = reload_fixture(LFM3, 4, liquid_fields(LFM3), "-")?;
    let mut batch = BatchExt::prompt(&[1, 2, 3, 4, 5, 6, 7], 0);
    for (row, pos) in batch.rows.iter_mut().zip([0, 8, 8, 8, 9, 20, 20]) {
        row.position = Some(pos);
    }
    batch.rows[5].input = Input::Embedding(vec![0.31; 16]);
    let run = |rollback: bool| -> Result<Vec<f32>> {
        let mut context = Context::new(&model, Default::default())?;
        context.process(&batch)?;
        if rollback {
            assert!(
                context
                    .process(&BatchExt::prompt(&[9, 10, 11, 128], 0))
                    .is_err()
            );
        }
        context.process(&BatchExt::prompt(&[12], 0))?;
        Ok(context.logits(0).unwrap().to_vec())
    };
    assert_eq!(run(false)?, run(true)?);
    Ok(())
}

#[test]
fn llama4_chunk_cache() -> Result<()> {
    for window in [None, Some(0), Some(128)] {
        let mut fields = vec![
            ("context_length", Value::U32(32768)),
            ("interleave_moe_layer_step", Value::U32(2)),
            ("expert_count", Value::U32(4)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(20)),
        ];
        if let Some(size) = window {
            fields.push(("attention.sliding_window", Value::U32(size)));
        }
        let model = reload_fixture(LLAMA4, 4, fields, "-")?;
        for flash in [false, true] {
            let mut s = model.session(flash)?;
            let mut scores = vec![];
            let positions = [0, 128, 8190, 8191, 8192, 8192, 8193, 16383, 16384, 24577];
            for (i, pos) in positions.into_iter().enumerate() {
                if i == 4 {
                    assert!(s.decode_at(128, pos).is_err());
                    assert_eq!(s.total_cached_rows(), 16);
                }
                let out = s.decode_at(i + 1, pos)?;
                scores.push(out);
                let local = if window == Some(0) {
                    i + 1
                } else {
                    [1, 2, 3, 4, 1, 2, 3, 4, 1, 1][i]
                };
                assert_eq!(s.total_cached_rows(), 3 * local + i + 1);
                assert_eq!(s.cached_rows_for_layer(3), Some(i + 1));
            }
            s.truncate(4);
            assert!(s.decode_at(5, 8190).is_err());
            assert!(s.decode_at(5, 32768).is_err());
            assert_eq!(s.decode(5)?, scores[4]);
            assert_eq!(s.decode_at(6, 8192)?, scores[5]);
            assert!(s.extend(&[7, 128]).is_err());
            assert_eq!(s.decode(7)?, scores[6]);
        }
    }
    Ok(())
}

fn check_recurrent_cache(model: &Model, arch: Arch) -> Result<()> {
    let ids: Vec<_> = (0..17).map(|i| (i * 7 + 1) % 128).collect();
    for flash in [false, true] {
        let mut s = model.session(flash)?;
        let mut scores = vec![];
        for &id in &ids {
            let out = s.decode(id)?;
            assert!(out.iter().all(|v| v.is_finite()));
            scores.push(out);
        }
        let n = ids.len();
        let expected = match arch {
            RWKV6 | RWKV7 | RWKV6QWEN2 | ARWKV7 => [1; 4],
            MAMBA | MAMBA2 => [2; 4],
            FALCON_H1 => [n; 4],
            NEMOTRON_H | NEMOTRON_H_MOE => [2, n, n, n],
            QWEN35 | QWEN35MOE | QWEN3NEXT | CLOVER_MOE => [2, 2, 2, n],
            _ => [2, n, 2, n],
        };
        for (i, rows) in expected.iter().enumerate() {
            assert_eq!(
                s.cached_rows_for_layer(i),
                Some(*rows),
                "{arch:?} layer {i}"
            );
        }
        let parallel = if arch == FALCON_H1 { 8 } else { 0 };
        assert_eq!(
            s.total_cached_rows(),
            expected.iter().sum::<usize>() + parallel
        );
        s.truncate(6);
        assert_eq!(s.decode(ids[6])?, scores[6]);
        assert!(s.extend(&[4, 5, 128]).is_err());
        assert_eq!(s.decode(ids[7])?, scores[7]);
        s.truncate(1);
        assert_eq!(s.decode(ids[1])?, scores[1]);
    }
    Ok(())
}

fn check_window_schedule(model: &Model, arch: Arch) -> Result<()> {
    for flash in [false, true] {
        let mut s = model.session(flash)?;
        let positions = if arch == SMALLTHINKER {
            [0, 1, 4095, 4096, 4096, 4097, 8200, 8201, 8202]
        } else {
            [0, 1, 2, 3, 3, 4, 8, 9, 10]
        };
        let mut outputs = Vec::new();
        for (i, pos) in positions.into_iter().enumerate() {
            let logits = s.decode_at(i + 1, pos)?;
            assert!(logits.iter().all(|v| v.is_finite()));
            outputs.push(logits);
            let width = if arch == SMALLTHINKER { 4096 } else { 2 };
            let local = positions[..=i].iter().filter(|&&p| pos - p < width).count();
            let global = if matches!(arch, COHERE2MOE | LAGUNA | SMALLTHINKER) {
                0
            } else {
                3
            };
            for layer in 0..4 {
                let expected = if layer == global { i + 1 } else { local };
                assert_eq!(
                    s.cached_rows_for_layer(layer),
                    Some(expected),
                    "{arch:?} layer {layer} at {pos}"
                );
            }
        }
        s.truncate(5);
        assert_eq!(s.decode(6)?, outputs[5]);
        assert!(s.extend(&[10, 11, 128]).is_err());
        assert_eq!(s.decode_at(7, positions[6])?, outputs[6]);
    }
    Ok(())
}

#[test]
fn sparse_positions_in_local_windows() -> Result<()> {
    check_window_schedule(
        &reload_fixture(
            OLMO2,
            4,
            vec![("attention.sliding_window", Value::U32(2))],
            "-",
        )?,
        OLMO2,
    )?;
    // SmallThinker treats a positive window as enabling a fixed 4096-position span.
    let fields = vec![
        ("attention.sliding_window", Value::U32(1)),
        ("context_length", Value::U32(16384)),
        ("interleave_moe_layer_step", Value::U32(2)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(20)),
        ("expert_gating_func", Value::U32(1)),
    ];
    check_window_schedule(&reload_fixture(SMALLTHINKER, 4, fields, "-")?, SMALLTHINKER)
}
