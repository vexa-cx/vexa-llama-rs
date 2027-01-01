use gguf::{Tensor, Value};
use std::io::Result;
use vexa_llama_rs::{Arch, Error, Model, ModelParams};
const TINY: &[u8] = include_bytes!("../../../tests/fixtures/tiny.gguf");
fn inspect(data: &[u8]) -> Result<Model> {
    Model::load_from_reader(
        data,
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )
}
#[test]
fn every_architecture_dispatches() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    m.tensors.clear();
    let mut missing = 0;
    for (i, &arch) in Arch::ALL.iter().enumerate() {
        assert_eq!(arch as usize, i);
        let meta = m
            .metadata
            .iter_mut()
            .find(|e| e.0 == "general.architecture")
            .unwrap();
        meta.1 = Value::Bytes(arch.name().as_bytes());
        let bytes = m.encode()?;
        let loaded = inspect(&bytes)?;
        assert_eq!(loaded.arch(), arch);
        let spec = arch.layout();
        if !matches!(arch, Arch::GPTJ | Arch::CLIP) {
            assert!(!spec.keys().is_empty(), "{arch:?}");
            assert!(!spec.tensor_patterns().is_empty(), "{arch:?}");
            assert!(!spec.required_tensors().is_empty(), "{arch:?}");
        }
        for k in spec.required_keys() {
            assert!(spec.keys().contains(k), "{arch:?} {k}")
        }
        for t in spec.required_tensors() {
            assert!(spec.tensor_patterns().contains(t), "{arch:?} {t}")
        }
        match loaded.arch().check_graph() {
            Ok(()) => assert!(matches!(
                arch,
                Arch::LLAMA
                    | Arch::MOSHI
                    | Arch::PLAMO3
                    | Arch::COGVLM
                    | Arch::RND1
                    | Arch::HUNYUAN_VL
                    | Arch::MISTRAL4
                    | Arch::SPARK2_5
                    | Arch::ERGO
                    | Arch::MAION_CODER
                    | Arch::DOMYN_EDGE
                    | Arch::BIENENELFE1
                    | Arch::KOLIBRI1
                    | Arch::MAPLE
                    | Arch::PLM
                    | Arch::CHAMELEON
                    | Arch::TALKIE
                    | Arch::MAINCODER
                    | Arch::NANBEIGE
                    | Arch::DREAM
                    | Arch::LLADA
                    | Arch::LLADA_MOE
                    | Arch::JAIS
                    | Arch::PANGU_EMBED
                    | Arch::LLAMA_EMBED
                    | Arch::CLOVER_MOE
                    | Arch::VLLM_DECISION2
                    | Arch::FLINT
                    | Arch::COHERE2MOE
                    | Arch::MINICPM5_MOE
                    | Arch::LAGUNA
                    | Arch::MELLUM
                    | Arch::STEP35
                    | Arch::MIMO2
                    | Arch::AFMOE
                    | Arch::MINIMAX_M3
                    | Arch::OPENAI_MOE
                    | Arch::MINIMAX_M2
                    | Arch::RWKV6QWEN2
                    | Arch::ARWKV7
                    | Arch::KIMI_LINEAR
                    | Arch::BAILINGMOE3
                    | Arch::BITNET
                    | Arch::SMALLTHINKER
                    | Arch::APERTUS
                    | Arch::EXAONE_MOE
                    | Arch::DOTS1
                    | Arch::HUNYUAN_DENSE
                    | Arch::HUNYUAN_MOE
                    | Arch::EXAONE4
                    | Arch::BAILINGMOE
                    | Arch::BAILINGMOE2
                    | Arch::FALCON_H1
                    | Arch::NEMOTRON_H_MOE
                    | Arch::NEMOTRON_H
                    | Arch::LFM2
                    | Arch::LFM2MOE
                    | Arch::LFM3
                    | Arch::MINICPM3
                    | Arch::PADDLEOCR
                    | Arch::DEEPSEEK2OCR
                    | Arch::GLM_DSA
                    | Arch::ERNIE4_5
                    | Arch::ERNIE4_5_MOE
                    | Arch::CHATGLM
                    | Arch::GLM4
                    | Arch::GLM4_MOE
                    | Arch::DEEPSEEK
                    | Arch::ARCTIC
                    | Arch::PHIMOE
                    | Arch::OLMOE
                    | Arch::PLAMO
                    | Arch::COMMAND_R
                    | Arch::COHERE2
                    | Arch::OPENELM
                    | Arch::GRANITE_SWITCH
                    | Arch::GRANITE_MOE
                    | Arch::GRANITE_SWA
                    | Arch::GRANITE_HYBRID
                    | Arch::QWEN3TTS
                    | Arch::QWEN3VL
                    | Arch::QWEN3VLMOE
                    | Arch::QWEN35MOE
                    | Arch::XVERSE
                    | Arch::ORION
                    | Arch::CODESHELL
                    | Arch::ARCEE
                    | Arch::EXAONE
                    | Arch::SEED_OSS
                    | Arch::JAIS2
                    | Arch::NEMOTRON
                    | Arch::OLMO
                    | Arch::OLMO2
                    | Arch::INTERNLM2
                    | Arch::SMOLLM3
                    | Arch::MINICPM
                    | Arch::GRANITE
                    | Arch::MISTRAL3
                    | Arch::GEMMA_EMBEDDING
                    | Arch::BAICHUAN
                    | Arch::BLOOM
                    | Arch::REFACT
                    | Arch::STARCODER
                    | Arch::STARCODER2
                    | Arch::STABLELM
                    | Arch::QWEN
                    | Arch::QWEN2VL
                    | Arch::LLAMA4
                    | Arch::QWEN2
                    | Arch::QWEN3
                    | Arch::QWEN3NEXT
                    | Arch::GEMMA
                    | Arch::GEMMA2
                    | Arch::GEMMA3
                    | Arch::PHI2
                    | Arch::PHI3
                    | Arch::DEEPSEEK2
                    | Arch::DEEPSEEK32
                    | Arch::QWEN2MOE
                    | Arch::GROK
                    | Arch::DBRX
                    | Arch::MAMBA
                    | Arch::MAMBA2
                    | Arch::JAMBA
                    | Arch::RWKV6
                    | Arch::RWKV7
                    | Arch::BERT
                    | Arch::JINA_BERT_V2
                    | Arch::JINA_BERT_V3
                    | Arch::NOMIC_BERT
                    | Arch::NOMIC_BERT_MOE
                    | Arch::MODERN_BERT
                    | Arch::NEO_BERT
                    | Arch::EUROBERT
                    | Arch::DECI
                    | Arch::FALCON
                    | Arch::GPTNEOX
                    | Arch::MPT
                    | Arch::GPT2
                    | Arch::GEMMA4
                    | Arch::QWEN35
                    | Arch::QWEN3MOE
            )),
            Err(Error::Arch(msg)) => {
                assert_eq!(msg, format!("graph not ported: {arch:?}"));
                missing += 1
            }
        }
    }
    assert_eq!((Arch::ALL.len(), missing), (188, 46));
    assert!(matches!(Arch::UNKNOWN.check_graph(), Err(Error::Arch(_))));
    let err = "unlisted-arch".parse::<Arch>().unwrap_err();
    assert!(matches!(
        err.get_ref().and_then(|e| e.downcast_ref::<Error>()),
        Some(Error::Arch(_))
    ));
    Ok(())
}
#[test]
fn architecture_namespaces() -> Result<()> {
    let mut m = gguf::Model::parse(TINY)?;
    m.metadata
        .push(("llama.custom.field", Value::Array(4, vec![Value::U32(777)])));
    m.metadata.push(("vendor.new", Value::Bytes(b"opaque")));
    let data = m.encode()?;
    let loaded = inspect(&data)?;
    let hp = loaded.hparams()?;
    assert_eq!(
        hp["llama.custom.field"],
        Value::Array(4, vec![Value::U32(777)])
    );
    assert!(!hp.contains_key("vendor.new"));
    loaded.validate_layout()?;
    let mut saved = vec![];
    loaded.save(&mut saved)?;
    assert_eq!(saved, data);
    assert!(
        Arch::T5
            .layout()
            .tensor_patterns()
            .contains(&"enc.blk.{i}.attn_o.weight")
    );
    assert!(
        Arch::QWEN3MOE
            .layout()
            .required_tensors()
            .contains(&"blk.{i}.ffn_up_exps.weight")
    );
    Ok(())
}
fn mamba() -> Result<gguf::Model<'static>> {
    let mut m = gguf::Model::parse(TINY)?;
    m.metadata.retain(|(k, _)| k.starts_with("tokenizer."));
    m.metadata.extend([
        ("general.architecture", Value::Bytes(b"mamba")),
        ("mamba.block_count", Value::U32(1)),
        ("mamba.embedding_length", Value::U32(8)),
        ("mamba.context_length", Value::U32(64)),
        ("mamba.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("mamba.ssm.inner_size", Value::U32(16)),
        ("mamba.ssm.conv_kernel", Value::U32(4)),
        ("mamba.ssm.time_step_rank", Value::U32(2)),
        ("mamba.ssm.state_size", Value::U32(8)),
    ]);
    m.tensors.clear();
    static ZERO: [u8; 4096] = [0; 4096];
    for (name, dims) in [
        ("token_embd.weight", vec![8, 128]),
        ("output_norm.weight", vec![8]),
        ("blk.0.attn_norm.weight", vec![8]),
        ("blk.0.ssm_in.weight", vec![8, 32]),
        ("blk.0.ssm_conv1d.weight", vec![4, 16]),
        ("blk.0.ssm_conv1d.bias", vec![16]),
        ("blk.0.ssm_x.weight", vec![16, 18]),
        ("blk.0.ssm_dt.weight", vec![2, 16]),
        ("blk.0.ssm_dt.bias", vec![16]),
        ("blk.0.ssm_a", vec![8, 16]),
        ("blk.0.ssm_d", vec![16]),
        ("blk.0.ssm_out.weight", vec![16, 8]),
    ] {
        let data = &ZERO[..dims.iter().product::<u64>() as usize * 4];
        m.tensors.push(Tensor {
            name,
            dims,
            dtype: 0,
            data,
        });
    }
    Ok(m)
}
#[test]
fn recurrent_declarations() -> Result<()> {
    let mut m = mamba()?;
    let bytes = m.encode()?;
    inspect(&bytes)?.validate_layout()?;
    let decoder = Model::load_from_reader(bytes.as_slice(), Default::default())?;
    assert_eq!(decoder.logits(&[1, 2], false)?, vec![0.; 128]);
    m.tensors.retain(|t| t.name != "blk.0.ssm_a");
    assert_eq!(
        inspect(&m.encode()?)?
            .validate_layout()
            .unwrap_err()
            .to_string(),
        "missing tensor blk.0.ssm_a"
    );
    let key = "mamba.ssm.state_size";
    m.metadata.iter_mut().find(|e| e.0 == key).unwrap().1 = Value::Bool(true);
    assert!(
        inspect(&m.encode()?)?
            .validate_layout()
            .unwrap_err()
            .to_string()
            .contains(key)
    );
    m.metadata.retain(|e| e.0 != key);
    assert!(
        inspect(&m.encode()?)?
            .validate_layout()
            .unwrap_err()
            .to_string()
            .contains(key)
    );
    Ok(())
}
#[test]
fn expert_limits() -> Result<()> {
    let mut m = mamba()?;
    m.metadata.extend([
        ("mamba.expert_count", Value::U32(8)),
        (
            "mamba.expert_used_count",
            Value::Array(4, vec![Value::U32(9)]),
        ),
    ]);
    assert!(
        inspect(&m.encode()?)?
            .validate_layout()
            .unwrap_err()
            .to_string()
            .contains("expert_used_count")
    );
    m.metadata.pop();
    m.metadata.extend([
        ("mamba.expert_used_count", Value::U32(2)),
        ("mamba.expert_group_count", Value::U32(3)),
    ]);
    assert!(
        inspect(&m.encode()?)?
            .validate_layout()
            .unwrap_err()
            .to_string()
            .contains("expert_group_count")
    );
    Ok(())
}
