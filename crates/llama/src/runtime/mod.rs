//! Incremental scalar CPU decoder.
mod decision;
mod delta;
mod diffusion;
pub use diffusion::DiffusionSchedule;
mod encoder;
mod gemma4;
mod kda;
mod lfm;
mod mla;
mod msa;
mod rwkv;
mod ssm;
mod switch;
mod weights;
use crate::Arch;
use gguf::Value;
use std::collections::VecDeque;
use std::io::{Error, ErrorKind, Result};
pub use weights::{LoraFactor, lora_target};
use weights::{Weights, dot};

// mirrors: src/models/llama4.cpp::load_arch_hparams
const LLAMA4_CHUNK: usize = 8192;

// mirrors: src/llama-model.cpp maps both names to the same graph.
fn bienenelfe(arch: Arch) -> bool {
    matches!(arch, Arch::BIENENELFE1 | Arch::KOLIBRI1)
}

fn bad(key: &str) -> Error {
    Error::new(
        ErrorKind::InvalidData,
        format!("invalid decoder parameter {key}"),
    )
}
fn add(x: &mut [f32], y: &[f32]) -> Result<()> {
    if x.len() != y.len() {
        return Err(bad("residual width"));
    }
    for (a, b) in x.iter_mut().zip(y) {
        *a += b
    }
    Ok(())
}
fn unit_rms(x: &mut [f32], eps: f32, gain: f32) {
    let scale = gain / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for v in x {
        *v *= scale;
    }
}
fn rms(x: &mut [f32], eps: f32, w: &[f32]) {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (a, b) in x.iter_mut().zip(w) {
        *a *= scale * b
    }
}
struct Layer {
    normalize_after: bool,
    yarn: Option<Yarn>,
    value_width: usize,
    value_scale: f32,
    msa: Option<msa::Index>,
    swiglu_limits: [f32; 2],
    kda: Option<kda::Kda>,
    xielu: Option<[f32; 4]>,
    ada: Vec<f32>,
    skip_ff: bool,
    ssm: Option<ssm::Ssm>,
    width: usize,
    rot: usize,
    source: Option<usize>,
    full_indexer: bool,
    taps: usize,
    lfm_post: bool,
    window: usize,
    delta: Option<delta::Delta>,
    routed: bool,
    experts_used: usize,
    chunk: bool,
    rope: bool,
    base: f32,
    prefix: String,
    heads: usize,
    kv: usize,
}
fn cap(x: f32, limit: f32) -> f32 {
    if limit > 0. {
        limit * (x / limit).tanh()
    } else {
        x
    }
}
pub(crate) struct CpuGraph {
    bounded: bool,
    recurrent_limits: Vec<Option<usize>>,
    text_rope_sections: Option<(usize, usize)>,
    residual: f32,
    temperature: f32,
    floor: usize,
    parallel: bool,
    alibi: f32,
    wkv: usize,
    rescale: usize,
    clamp: f32,
    embedding_scale: f32,
    logit_scale: f32,
    mla: Option<mla::Mla>,
    gemma: bool,
    post: bool,
    attn_cap: f32,
    final_cap: f32,
    scale: f32,
    w: Weights,
    arch: Arch,
    layers: Vec<Layer>,
    context: usize,
    expert_scale: f32,
    router_sigmoid: bool,
    router_normalize: bool,
    router_shared: bool,
    router: Option<switch::Router>,
    deepstack: usize,
    per: usize,
    kq_norm: bool,
    swin: bool,
    cohere_ln: bool,
    decision_eps: Option<f32>,
    eps: f32,
    used: usize,
}
struct Entry {
    k: Vec<f32>,
    v: Vec<f32>,
}
/// Independent sequence state borrowing immutable decoder weights.
pub struct Session<'a> {
    g: &'a CpuGraph,
    routes: Vec<(usize, u64)>,
    positions: Vec<usize>,
    cache: Vec<VecDeque<Entry>>,
    replay_inputs: Vec<crate::Input>,
    flash: bool,
}

// mirrors: ggml/src/ggml.c::ggml_rope_yarn_corr_dims and ggml/src/ggml-cpu/ops.cpp::rope_yarn
// YaRN, MIT copyright 2023 Jeffrey Quesnelle and Bowen Peng.
#[derive(Clone, Copy)]
struct Yarn {
    low: f32,
    high: f32,
    scale: f32,
    extension: f32,
    gain: f32,
}
impl Yarn {
    fn rotation(self, j: usize, theta: f32) -> (f32, f32) {
        let ramp = 1. - ((j as f32 - self.low) / (self.high - self.low).max(0.001)).clamp(0., 1.);
        let mix = ramp * self.extension;
        let angle = theta * self.scale * (1. - mix) + theta * mix;
        let (s, c) = angle.sin_cos();
        (s * self.gain, c * self.gain)
    }
}
impl CpuGraph {
    pub(crate) fn build(
        f: &gguf::Model<'_>,
        arch: Arch,
        vocab: usize,
        threads: usize,
    ) -> Result<Self> {
        let meta = |s: &str| {
            let key = format!("{}.{s}", arch.name());
            f.metadata.iter().find(|e| e.0 == key).map(|e| &e.1)
        };
        let int = |s: &str, i: usize, default: usize| {
            let v = match meta(s) {
                Some(Value::Array(_, a)) => Some(a.get(i).ok_or_else(|| bad(s))?),
                v => v,
            };
            match v {
                Some(Value::Bool(b)) => Ok(usize::from(*b)),
                Some(Value::U32(n)) => Ok(*n as usize),
                Some(Value::I32(n)) if *n >= 0 => Ok(*n as usize),
                None => Ok(default),
                _ => Err(bad(s)),
            }
        };
        let float = |s: &str, default: f32| match meta(s) {
            Some(Value::F32(n)) if n.is_finite() && *n > 0. => Ok(*n),
            None => Ok(default),
            _ => Err(bad(s)),
        };
        let context = int("context_length", 0, 0)?;
        let d = int("embedding_length", 0, 0)?;
        let count = int("block_count", 0, 0)?;
        let deepstack = if matches!(arch, Arch::QWEN3TTS | Arch::QWEN3VL | Arch::QWEN3VLMOE) {
            int("n_deepstack_layers", 0, 0)?
        } else {
            0
        };
        if deepstack > count {
            return Err(bad("n_deepstack_layers"));
        }
        let rwkv = matches!(
            arch,
            Arch::RWKV6QWEN2 | Arch::ARWKV7 | Arch::RWKV6 | Arch::RWKV7
        );
        let wkv = if rwkv { int("wkv.head_size", 0, 0)? } else { 0 };
        if rwkv && (wkv == 0 || d % wkv != 0) {
            return Err(bad("wkv.head_size"));
        }
        let rescale = if arch == Arch::RWKV6 {
            int("rescale_every_n_layers", 0, 0)?
        } else {
            0
        };
        let pure = rwkv || matches!(arch, Arch::MAMBA | Arch::MAMBA2);
        let h = if pure {
            1
        } else {
            int("attention.head_count", 0, 0)?
        };
        if [context, d, count, h, vocab].contains(&0) || count > f.tensors.len() {
            return Err(bad("dimensions"));
        }
        let hybrid_mla = matches!(arch, Arch::KIMI_LINEAR | Arch::BAILINGMOE3);
        let lower = if arch == Arch::BAILINGMOE3 {
            if int("kda.safe_gate", 0, 1)? != 1 || int("nextn_predict_layers", 0, 0)? != 0 {
                return Err(bad("unsupported BailingMoE3 gates or NextN"));
            }
            match meta("kda.gate_lower_bound") {
                Some(Value::F32(v)) if v.is_finite() && *v < 0. => Some(*v),
                _ => return Err(bad("KDA gate lower bound")),
            }
        } else {
            None
        };
        let deep = hybrid_mla
            || matches!(
                arch,
                Arch::MISTRAL4
                    | Arch::DEEPSEEK2
                    | Arch::DEEPSEEK32
                    | Arch::GLM_DSA
                    | Arch::MINICPM3
                    | Arch::PLM
            );
        let width = int("attention.key_length", 0, d / h)?;
        let width = if deep {
            int("attention.key_length_mla", 0, width)?
        } else {
            width
        };
        let rot = if arch == Arch::DEEPSEEK2OCR {
            width
        } else {
            int("rope.dimension_count", 0, width)?
        };
        // mirrors: src/models/dream.cpp, llada.cpp and llada-moe.cpp
        if matches!(
            arch,
            Arch::DREAM | Arch::LLADA | Arch::LLADA_MOE | Arch::RND1
        ) && (rot != width || width.checked_mul(h) != Some(d))
        {
            return Err(bad("diffusion head geometry"));
        }
        if rot == 0
            || rot % 2 != 0
            || rot > width
            || !deep
                && !matches!(arch, Arch::MIMO2 | Arch::PLAMO3)
                && int("attention.value_length", 0, d / h)? != width
        {
            return Err(bad("head width"));
        }
        // mirrors: src/models/cogvlm.cpp::get_rope_params uses plain RoPE.
        let mut base = if arch == Arch::COGVLM {
            10000.
        } else {
            float("rope.freq_base", 10000.)?
        };
        // mirrors: src/models/hunyuan-dense.cpp inherits hunyuan-vl.cpp
        if matches!(
            arch,
            Arch::OPENAI_MOE
                | Arch::SMALLTHINKER
                | Arch::APERTUS
                | Arch::HUNYUAN_VL
                | Arch::HUNYUAN_DENSE
                | Arch::CHAMELEON
                | Arch::TALKIE
                | Arch::MAINCODER
                | Arch::HUNYUAN_MOE
                | Arch::DOTS1
                | Arch::EXAONE_MOE
        ) && rot != width
        {
            return Err(bad("full rotary head required"));
        }
        let hunyuan_dense = matches!(arch, Arch::HUNYUAN_DENSE | Arch::HUNYUAN_VL);
        // mirrors: src/llama-batch.cpp expands text positions to [p, p, p, 0].
        let mut text_rope_sections = None;
        if arch == Arch::HUNYUAN_VL {
            let key = "rope.dimension_sections";
            if let Some(value) = meta(key) {
                if matches!(value,Value::Array(_,v) if v.len()!=4) {
                    return Err(bad(key));
                }
                let mut total = 0usize;
                for i in 0..4 {
                    total = total.checked_add(int(key, i, 0)?).ok_or_else(|| bad(key))?;
                }
                if total > width {
                    return Err(bad(key));
                }
                let fourth = int(key, 3, 0)?;
                if int(key, 0, 0)? > 0 && int(key, 1, 0)? > 0 && fourth > 0 {
                    text_rope_sections = Some((total, total - fourth));
                }
            }
        }
        if hunyuan_dense && !matches!(meta("rope.scaling.alpha"), None | Some(Value::F32(0.))) {
            let alpha = float("rope.scaling.alpha", 1.)?;
            if width <= 2 {
                return Err(bad("NTK head width"));
            }
            base *= alpha.powf(width as f32 / (width - 2) as f32);
            if !base.is_finite() || base == 0. {
                return Err(bad("NTK frequency base"));
            }
        }
        // mirrors: src/models/cohere2moe.cpp and src/models/minicpm5-moe.cpp
        // mirrors: src/models/flint.cpp, independent sliding attention and rotary masks
        // mirrors: src/models/bienenelfe1.cpp::load_arch_hparams
        let is_bienenelfe = bienenelfe(arch);
        if is_bienenelfe
            && (int("expert_shared_count", 0, 0)? != 1
                || int("expert_shared_feed_forward_length", 0, 0)? == 0
                || !matches!(int("expert_gating_func", 0, 0)?, 1 | 2)
                || int("expert_weights_norm", 0, 2)? > 1)
        {
            return Err(bad("Bienenelfe expert settings"));
        }
        // mirrors: src/models/spark2-5.cpp. RoPE is enabled on global and local layers.
        let spark = arch == Arch::SPARK2_5;
        if spark {
            let key = "attention.sliding_window_pattern";
            if int("attention.sliding_window", 0, 0)? == 0
                || !matches!(meta(key),Some(Value::Array(_,v)) if v.len()==count)
            {
                return Err(bad("Spark window schedule"));
            }
            for i in 0..count {
                if int(key, i, 2)? > 1 {
                    return Err(bad(key));
                }
            }
        }
        // mirrors: src/models/ergo.cpp::load_arch_hparams
        let ergo = arch == Arch::ERGO;
        if ergo {
            let lead = int("leading_dense_block_count", 0, count + 1)?;
            if lead > count
                || int("attention.sliding_window", 0, 0)? == 0
                || rot != width
                || (lead < count
                    && (int("expert_used_count", 0, 0)? == 0
                        || int("expert_shared_feed_forward_length", 0, 0)? == 0))
            {
                return Err(bad("Ergo layer settings"));
            }
            let mask = "attention.sliding_window_pattern";
            if let Some(Value::Array(_, v)) = meta(mask) {
                if v.len() != count {
                    return Err(bad(mask));
                }
                for i in 0..count {
                    if int(mask, i, 2)? > 1 {
                        return Err(bad(mask));
                    }
                }
            }
        }
        // mirrors: src/models/maion-coder.cpp::load_arch_hparams
        let maion = arch == Arch::MAION_CODER;
        let local_rope = is_bienenelfe || maion || arch == Arch::MAPLE;
        if maion
            && (int("interleave_moe_layer_step", 0, 0)? == 0 || int("moe_latent_size", 0, 0)? == 0)
        {
            return Err(bad("Maion expert schedule"));
        }
        // mirrors: src/models/maple.cpp::load_arch_hparams
        if local_rope {
            let mask = "attention.sliding_window_pattern";
            if !matches!(meta(mask),Some(Value::Array(_,v)) if v.len()==count)
                || int("attention.sliding_window", 0, 0)? == 0
                || rot != width
            {
                return Err(bad("local attention layout"));
            }
            for i in 0..count {
                if int(mask, i, 2)? > 1 || !maion && int("expert_feed_forward_length", i, 0)? == 0 {
                    return Err(bad("local attention layer metadata"));
                }
            }
        }
        if matches!(arch, Arch::FLINT | Arch::DOMYN_EDGE) {
            for key in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
                if !matches!(meta(key),Some(Value::Array(_,v)) if v.len()==count) {
                    return Err(bad("layer mask length"));
                }
                for i in 0..count {
                    if int(key, i, 2)? > 1 {
                        return Err(bad("layer mask value"));
                    }
                }
            }
        }
        if arch == Arch::FLINT
            && (int("expert_shared_feed_forward_length", 0, 0)? == 0
                || !matches!(int("expert_gating_func", 0, 0)?, 1 | 2)
                || meta("expert_shared_count").is_none()
                || meta("expert_weights_norm").is_none()
                || int("attention.sliding_window", 0, 0)? == 0)
        {
            return Err(bad("Flint expert or window metadata"));
        }
        if matches!(arch, Arch::COHERE2MOE | Arch::MINICPM5_MOE | Arch::FLINT)
            && (meta("leading_dense_block_count").is_none()
                || meta("expert_feed_forward_length").is_none())
        {
            return Err(bad("missing expert layout"));
        }
        let cohere_ln = arch == Arch::COHERE2MOE
            && matches!(
                meta("attention.layer_norm_rms_epsilon"),
                None | Some(Value::F32(0.))
            );
        if cohere_ln && meta("attention.layer_norm_epsilon").is_none()
            || arch == Arch::COHERE2MOE
                && (rot != width
                    || int("nextn_predict_layers", 0, 0)? != 0
                    || meta("attention.sliding_window").is_none())
        {
            return Err(bad("Cohere2MoE configuration"));
        }
        if arch == Arch::MINICPM5_MOE
            && [
                "expert_shared_count",
                "expert_weights_norm",
                "expert_weights_scale",
            ]
            .iter()
            .any(|k| meta(k).is_none())
        {
            return Err(bad("MiniCPM5 expert metadata"));
        }
        let eps = float(
            if cohere_ln
                || arch == Arch::OLMO
                || crate::model::bert::supports(arch)
                    && !matches!(arch, Arch::NEO_BERT | Arch::EUROBERT)
                || matches!(
                    arch,
                    Arch::STARCODER
                        | Arch::STARCODER2
                        | Arch::CODESHELL
                        | Arch::ORION
                        | Arch::COMMAND_R
                        | Arch::COHERE2
                        | Arch::JAIS2
                        | Arch::JAIS
                        | Arch::NEMOTRON
                        | Arch::BLOOM
                        | Arch::STABLELM
                        | Arch::GPT2
                        | Arch::PHI2
                        | Arch::DBRX
                        | Arch::RWKV6
                        | Arch::RWKV7
                        | Arch::GPTNEOX
                        | Arch::FALCON
                        | Arch::MPT
                )
            {
                "attention.layer_norm_epsilon"
            } else {
                "attention.layer_norm_rms_epsilon"
            },
            1e-5,
        )?;
        // mirrors: src/models/qwen.cpp (older metadata used the LayerNorm key)
        let eps = if matches!(arch, Arch::QWEN | Arch::NEMOTRON_H | Arch::NEMOTRON_H_MOE)
            && meta("attention.layer_norm_rms_epsilon").is_none()
        {
            float("attention.layer_norm_epsilon", eps)?
        } else {
            eps
        };
        let used = if maion || arch == Arch::NEMOTRON_H_MOE {
            let mut max_used = 0;
            for i in 0..count {
                max_used = max_used.max(int("expert_used_count", i, 0)?);
            }
            max_used
        } else {
            int("expert_used_count", 0, 0)?
        };
        let experts = int("expert_count", 0, 0)?;
        // mirrors: src/llama-model.cpp treats a single Hunyuan expert as dense.
        let (experts, used) = if hunyuan_dense {
            if experts > 1 {
                return Err(bad("dense Hunyuan expert count"));
            }
            (0, 0)
        } else {
            (experts, used)
        };
        if hybrid_mla && used == 0
            || used > experts
            || (used == 0) != (experts == 0)
            || matches!(
                arch,
                Arch::OPENAI_MOE
                    | Arch::MINIMAX_M2
                    | Arch::AFMOE
                    | Arch::COHERE2MOE
                    | Arch::MINICPM5_MOE
                    | Arch::FLINT
                    | Arch::MINIMAX_M3
                    | Arch::DOTS1
                    | Arch::EXAONE_MOE
                    | Arch::HUNYUAN_MOE
                    | Arch::BAILINGMOE
                    | Arch::BAILINGMOE2
                    | Arch::SMALLTHINKER
                    | Arch::MELLUM
                    | Arch::LAGUNA
                    | Arch::MAPLE
                    | Arch::MAION_CODER
                    | Arch::BIENENELFE1
                    | Arch::KOLIBRI1
                    | Arch::QWEN3MOE
                    | Arch::LLADA_MOE
                    | Arch::RND1
                    | Arch::QWEN3VLMOE
                    | Arch::CLOVER_MOE
                    | Arch::QWEN35MOE
                    | Arch::QWEN3NEXT
                    | Arch::LLAMA4
                    | Arch::DBRX
                    | Arch::GROK
                    | Arch::QWEN2MOE
                    | Arch::PHIMOE
                    | Arch::ARCTIC
                    | Arch::OLMOE
                    | Arch::DEEPSEEK
                    | Arch::DEEPSEEK2OCR
                    | Arch::GLM_DSA
                    | Arch::GLM4_MOE
                    | Arch::ERNIE4_5_MOE
                    | Arch::LFM2MOE
                    | Arch::NEMOTRON_H_MOE
            ) && used == 0
        {
            return Err(bad("expert count"));
        }
        // mirrors: src/llama-model.cpp::get_yarn_attn_factor and src/llama-context.cpp
        let yarn = match meta("rope.scaling.type") {
            _ if arch == Arch::COGVLM => None,
            None | Some(Value::Bytes(b"none")) => None,
            Some(Value::Bytes(b"yarn")) if matches!(arch, Arch::LAGUNA | Arch::MELLUM) => {
                let orig = int("rope.scaling.original_context_length", 0, context)?;
                if orig == 0 || base <= 1. {
                    return Err(bad("YaRN context or base"));
                }
                let factor_key = if meta("rope.scaling.factor").is_some() {
                    "rope.scaling.factor"
                } else {
                    "rope.scale_linear"
                };
                let factor = match meta(factor_key) {
                    Some(Value::F32(0.)) => 1.,
                    _ => float(factor_key, 1.)?,
                };
                let extension = match meta("rope.scaling.yarn_ext_factor") {
                    Some(Value::F32(v)) if v.is_finite() && *v < 0. => 1.,
                    Some(Value::F32(0.)) => 0.,
                    _ => float("rope.scaling.yarn_ext_factor", 1.)?,
                };
                let dim = |beta: f32| {
                    rot as f32 * (orig as f32 / (beta * std::f32::consts::TAU)).ln()
                        / (2. * base.ln())
                };
                let low = dim(float("rope.scaling.yarn_beta_fast", 32.)?)
                    .floor()
                    .max(0.);
                let high = dim(float("rope.scaling.yarn_beta_slow", 1.)?)
                    .ceil()
                    .min((rot - 1) as f32);
                let gain = float("rope.scaling.attn_factor", 1.)?
                    * if extension == 0. {
                        float("rope.scaling.yarn_attn_factor", 1.)?
                    } else {
                        1. + 0.1 * factor.max(1.).ln()
                    };
                if !gain.is_finite()
                    || !factor.recip().is_finite()
                    || !high.is_finite()
                    || !low.is_finite()
                {
                    return Err(bad("YaRN parameters"));
                }
                Some(Yarn {
                    low,
                    high,
                    extension,
                    gain,
                    scale: factor.recip(),
                })
            }
            _ => return Err(Error::new(ErrorKind::Unsupported, "scaled RoPE")),
        };
        let w = Weights::load(f, threads, arch == Arch::GRANITE_SWITCH)?;
        let decision_eps = if arch == Arch::VLLM_DECISION2 {
            decision::validate(&w, d)?;
            Some(float("attention.layer_norm_epsilon", 1e-5)?)
        } else {
            None
        };
        let router = if arch == Arch::GRANITE_SWITCH {
            let count = int("adapters.count", 0, 0)?;
            let rank = int("adapters.lora_rank", 0, 0)?;
            if count > 4096 || !(1..=4096).contains(&rank) {
                return Err(bad("adapter dimensions"));
            }
            let a = "adapters.token_ids_activate";
            let b = "adapters.token_ids_substitute";
            for key in [a, b] {
                if !matches!(meta(key),Some(Value::Array(_,v)) if v.len()==count) {
                    return Err(bad(key));
                }
            }
            let mut tokens = Vec::new();
            for i in 0..count {
                let sub = int(b, i, 0)?;
                if sub >= vocab {
                    return Err(bad(b));
                }
                tokens.push((int(a, i, 0)?, sub));
            }
            Some(switch::Router {
                tokens,
                rank,
                gain: float("adapters.router_gain", 15.)?,
            })
        } else {
            None
        };
        w.expect("token_embd.weight", &[d, vocab])?;
        // mirrors: src/models/moshi.cpp permits input-only vocabulary entries.
        if arch == Arch::MOSHI {
            let shape = &w.get("output.weight")?.dims;
            if !matches!(shape.as_slice(),[n,rows] if *n==d && (1..=vocab).contains(rows))
                || rot != width
                || experts != 0
            {
                return Err(bad("Moshi output or attention geometry"));
            }
        } else if w.has("output.weight") {
            w.expect("output.weight", &[d, vocab])?;
        }
        // mirrors: src/models/gemma.cpp, gemma2.cpp, gemma3.cpp
        let four = arch == Arch::GEMMA4;
        let post = four || matches!(arch, Arch::GEMMA2 | Arch::GEMMA3);
        let per = if four {
            int("embedding_length_per_layer_input", 0, 0)?
        } else {
            0
        };
        let owners = count
            .checked_sub(int("attention.shared_kv_layers", 0, 0)?)
            .ok_or_else(|| bad("shared KV"))?;
        if four && owners < 2 {
            return Err(bad("KV owners"));
        }
        let gemma = post || arch == Arch::GEMMA;
        let dense = if gemma && !four
            || matches!(
                arch,
                Arch::GEMMA_EMBEDDING | Arch::LLAMA_EMBED | Arch::OLMO2 | Arch::SMOLLM3
            ) {
            crate::model::dense::validate(f, arch, vocab)?
        } else {
            vec![]
        };
        let limit = |name: &str| match meta(name) {
            Some(Value::F32(v)) if *v >= 0. && v.is_finite() => Ok(*v),
            None => Ok(0.),
            _ => Err(bad(name)),
        };
        let attn_cap = if arch == Arch::GEMMA2 {
            limit("attn_logit_softcapping")?
        } else {
            0.
        };
        let final_cap = if post || arch == Arch::GROK {
            limit("final_logit_softcapping")?
        } else {
            0.
        };
        let scale_dim = if matches!((arch, count), (Arch::GEMMA2, 46) | (Arch::GEMMA3, 62)) {
            d / h
        } else {
            width
        };
        // mirrors: src/models/grok.cpp and src/models/dbrx.cpp
        let clamp = if matches!(arch, Arch::DBRX | Arch::MPT) {
            limit("attention.clamp_kqv")?
        } else {
            0.
        };
        let grok = arch == Arch::GROK;
        let embedding_scale = if grok {
            float("embedding_scale", 78.38367)?
        } else {
            1.
        };
        let logit_scale = if grok {
            float("logit_scale", 0.57735026)?
        } else {
            1.
        };
        let attn_cap = if grok {
            float("attn_logit_softcapping", 30.)?
        } else {
            attn_cap
        };
        // mirrors: src/models/jais.cpp and src/models/llama-embed.cpp
        if arch == Arch::LLAMA_EMBED
            && (int("expert_count", 0, 0)? != 0 || int("attention.causal", 0, 0)? != 0)
        {
            return Err(bad("expected dense bidirectional Llama Embed"));
        }
        let scale = if arch == Arch::JAIS {
            (width as f32).recip()
        } else if matches!(arch, Arch::LLAMA_EMBED | Arch::NANBEIGE) {
            float("attention.scale", (width as f32).sqrt().recip())?
        } else if grok {
            float("attention.output_scale", 0.088388346)?
        } else if four {
            1.
        } else {
            (scale_dim as f32).sqrt().recip()
        };
        // mirrors: src/models/granite.cpp, minicpm.cpp and mistral3.cpp
        let mut residual = 1.;
        let mut embedding_scale = embedding_scale;
        // mirrors: src/models/command-r.cpp and cohere2.cpp
        let mut logit_scale = if matches!(
            arch,
            Arch::TALKIE | Arch::COMMAND_R | Arch::COHERE2 | Arch::COHERE2MOE
        ) {
            float("logit_scale", 1.)?
        } else {
            logit_scale
        };
        let mut scale = scale;
        if arch == Arch::MINICPM3 {
            embedding_scale = 12.;
            logit_scale = 256. / d as f32;
            residual = 1.4 / (count as f32).sqrt();
        }
        if matches!(
            arch,
            Arch::MINICPM
                | Arch::GRANITE
                | Arch::GRANITE_SWITCH
                | Arch::GRANITE_MOE
                | Arch::GRANITE_HYBRID
                | Arch::GRANITE_SWA
        ) {
            let mini = arch == Arch::MINICPM;
            residual = float(
                "residual_scale",
                if mini {
                    1.4 / (count as f32).sqrt()
                } else {
                    1.
                },
            )?;
            embedding_scale = float("embedding_scale", if mini { 12. } else { 1. })?;
            logit_scale = float("logit_scale", if mini { 256. / d as f32 } else { 1. })?.recip();
        }
        if matches!(
            arch,
            Arch::GRANITE
                | Arch::GRANITE_SWITCH
                | Arch::GRANITE_MOE
                | Arch::GRANITE_HYBRID
                | Arch::GRANITE_SWA
                | Arch::SMOLLM3
                | Arch::MISTRAL3
                | Arch::ARCEE
                | Arch::SEED_OSS
                | Arch::NEMOTRON_H
                | Arch::NEMOTRON_H_MOE
        ) {
            let factor = limit("attention.scale")?;
            if factor > 0. {
                scale = factor
            }
        }
        let temperature = if arch == Arch::MISTRAL3 {
            limit("attention.temperature_scale")?
        } else {
            0.
        };
        let floor = int("rope.scaling.original_context_length", 0, context)?;
        if temperature > 0. && floor == 0 {
            return Err(bad("temperature scale"));
        }
        let mla = if deep {
            let rank = int("attention.kv_lora_rank", 0, 0)?;
            let value = int(
                "attention.value_length_mla",
                0,
                int("attention.value_length", 0, d / h)?,
            )?;
            let top = if matches!(arch, Arch::DEEPSEEK32 | Arch::GLM_DSA) {
                int("attention.indexer.top_k", 0, 0)?
            } else {
                0
            };
            let index_heads = int("attention.indexer.head_count", 0, 0)?;
            let gating = match int("expert_gating_func", 0, 0)? {
                0 if arch == Arch::GLM_DSA => 2,
                0 => 1,
                n => n,
            };
            if rank == 0
                || value == 0
                || rot >= width
                || gating > 2
                || int("expert_group_count", 0, 1)? > 1
                || matches!(arch, Arch::DEEPSEEK32 | Arch::GLM_DSA)
                    && (top == 0 || index_heads == 0)
            {
                return Err(bad("MLA configuration"));
            }
            Some(mla::Mla {
                rank,
                value,
                top,
                index_heads,
                index_width: int("attention.indexer.key_length", 0, 0)?,
                sigmoid: gating == 2,
                normalize: arch == Arch::KIMI_LINEAR || int("expert_weights_norm", 0, 0)? != 0,
                multiplier: float("expert_weights_scale", 1.)?,
                shared: int("expert_shared_count", 0, 0)?.max(usize::from(hybrid_mla)),
            })
        } else {
            None
        };
        // mirrors: src/models/glm4-moe.cpp
        let glm = arch == Arch::GLM4_MOE;
        // mirrors: src/models/deepseek2ocr.cpp, full-width attention without MLA
        let ocr = arch == Arch::DEEPSEEK2OCR;
        if ocr && (base != 10000. || width != d / h) {
            return Err(bad("OCR attention geometry"));
        }
        // mirrors: src/models/bailingmoe.cpp and src/models/bailingmoe2.cpp
        // mirrors: src/models/dots1.cpp and src/models/exaone-moe.cpp
        let configurable = ergo
            || is_bienenelfe
            || matches!(arch, Arch::FLINT | Arch::LAGUNA | Arch::STEP35)
            || glm
            || ocr
            || matches!(
                arch,
                Arch::AFMOE
                    | Arch::COHERE2MOE
                    | Arch::MINICPM5_MOE
                    | Arch::MINIMAX_M3
                    | Arch::DOTS1
                    | Arch::EXAONE_MOE
                    | Arch::BAILINGMOE
                    | Arch::BAILINGMOE2
            );
        if arch == Arch::BAILINGMOE && (rot != width || int("expert_shared_count", 0, 0)? == 0) {
            return Err(bad("BailingMoE geometry or shared experts"));
        }
        // mirrors: src/models/exaone4.cpp
        if arch == Arch::EXAONE4 && (rot != width || int("nextn_predict_layers", 0, 0)? != 0) {
            return Err(bad("EXAONE4 geometry or NextN"));
        }
        let router_shared = matches!(
            arch,
            Arch::FLINT | Arch::LAGUNA | Arch::STEP35 | Arch::HUNYUAN_MOE | Arch::EXAONE_MOE
        ) || configurable && int("expert_shared_count", 0, 0)? > 0;
        let router_sigmoid = matches!(arch, Arch::MIMO2 | Arch::NEMOTRON_H_MOE)
            || (configurable && arch != Arch::BAILINGMOE
                || matches!(
                    arch,
                    Arch::MELLUM | Arch::MINIMAX_M2 | Arch::LFM2MOE | Arch::SMALLTHINKER
                ))
                && match int("expert_gating_func", 0, 0)? {
                    0 => {
                        glm || matches!(
                            arch,
                            Arch::LAGUNA
                                | Arch::STEP35
                                | Arch::ERGO
                                | Arch::AFMOE
                                | Arch::COHERE2MOE
                                | Arch::MINICPM5_MOE
                        )
                    }
                    2 => true,
                    1 => false,
                    _ => return Err(bad("expert_gating_func")),
                };
        let liquid = matches!(arch, Arch::LFM2 | Arch::LFM2MOE | Arch::LFM3);
        let kernel = if liquid {
            int("shortconv.l_cache", 0, 0)?
        } else {
            0
        };
        if liquid
            && (kernel < 2
                || int("attention.causal", 0, 1)? == 0
                || int("decision.block_count", 0, 0)? != 0)
        {
            return Err(bad("causal shortconv configuration"));
        }
        // mirrors: src/models/step35.cpp and src/models/mimo2.cpp
        let interleaved = matches!(arch, Arch::STEP35 | Arch::MIMO2);
        if interleaved
            && (!matches!(meta("attention.sliding_window_pattern"),Some(Value::Array(_,v)) if v.len()==count)
                || int("nextn_predict_layers", 0, 0)? != 0)
        {
            return Err(bad("sliding pattern or NextN"));
        }
        // mirrors: src/models/mellum.cpp
        if arch == Arch::MELLUM && (rot != width || int("nextn_predict_layers", 0, 0)? != 0) {
            return Err(bad("Mellum rotary dimensions or NextN"));
        }
        // mirrors: src/models/clover-moe.cpp, hybrid schedule and gated delta dimensions
        if arch == Arch::CLOVER_MOE {
            let heads = int("ssm.time_step_rank", 0, 0)?;
            let groups = int("ssm.group_count", 0, 0)?;
            let state = int("ssm.state_size", 0, 0)?;
            if heads == 0
                || groups == 0
                || heads % groups != 0
                || state == 0
                || state.checked_mul(heads) != Some(int("ssm.inner_size", 0, 0)?)
                || int("ssm.conv_kernel", 0, 0)? == 0
            {
                return Err(bad("Clover delta dimensions"));
            }
            let mask = "attention.recurrent_layers";
            let interval = int("full_attention_interval", 0, 0)?;
            if meta(mask).is_none() && interval == 0
                || matches!(meta(mask),Some(Value::Array(_,v)) if v.len()!=count)
            {
                return Err(bad("Clover schedule"));
            }
            let mut recurrent = 0;
            for i in 0..count {
                recurrent +=
                    usize::from(int(mask, i, usize::from((i + 1) % interval.max(1) != 0))? != 0);
            }
            if recurrent == 0 || recurrent == count {
                return Err(bad("Clover requires hybrid attention"));
            }
        }
        let mut layers = vec![];
        // mirrors: src/models/nanbeige.cpp. Repeat physical weights with a separate cache per logical slot.
        let (slots, normalize_loops) = if arch == Arch::NANBEIGE {
            let loops = int("num_loops", 0, 1)?;
            let slots = count
                .checked_mul(loops)
                .filter(|n| (1..=512).contains(n))
                .ok_or_else(|| bad("Nanbeige logical layer count"))?;
            (slots, int("skip_loop_final_norm", 0, 0)? == 0)
        } else {
            (count, false)
        };
        for slot in 0..slots {
            let i = slot % count;
            let heads = if pure {
                1
            } else {
                int("attention.head_count", i, h)?
            };
            // mirrors: src/models/glm-dsa.cpp::GLM_5_2_DEFAULT_INDEXER_TYPES
            let full_indexer = if arch == Arch::GLM_DSA {
                let default = context < 1_048_576 || i < 2 || (i < 78 && i % 4 == 2);
                match int("attention.indexer.types", i, usize::from(default))? {
                    1 => true,
                    0 if i > 0 => false,
                    _ => return Err(bad("attention.indexer.types")),
                }
            } else {
                true
            };
            let kv = if ocr {
                heads
            } else if pure {
                1
            } else {
                int("attention.head_count_kv", i, heads)?
            };
            // mirrors: src/models/nemotron-h.cpp. One operator per residual block.
            let nemotron = matches!(arch, Arch::NEMOTRON_H | Arch::NEMOTRON_H_MOE);
            let ffn_only = nemotron && int("feed_forward_length", i, 0)? > 0;
            let heads = if ffn_only {
                0
            } else if nemotron && kv == 0 {
                1
            } else {
                heads
            };
            // mirrors: src/models/jamba.cpp::load_arch_hparams
            let recurrent = pure && !rwkv
                || nemotron && !ffn_only && kv == 0
                || matches!(arch, Arch::JAMBA | Arch::GRANITE_HYBRID) && kv == 0;
            let taps = if liquid && kv == 0 { kernel } else { 0 };
            let kda = if hybrid_mla && kv == 0 {
                let width = int("kda.head_dim", 0, 0)?;
                let taps = int("ssm.conv_kernel", 0, 0)?;
                if width == 0 || taps < 2 {
                    return Err(bad("KDA dimensions"));
                }
                Some(kda::Kda { width, taps, lower })
            } else {
                None
            };
            let kv = if recurrent || kda.is_some() || taps != 0 {
                1
            } else {
                kv
            };
            let ssm = if recurrent || arch == Arch::FALCON_H1 {
                Some(ssm::Ssm {
                    inner: int("ssm.inner_size", 0, 0)?,
                    kernel: int("ssm.conv_kernel", 0, 0)?,
                    rank: int("ssm.time_step_rank", 0, 0)?,
                    size: int("ssm.state_size", 0, 0)?,
                    second: matches!(
                        arch,
                        Arch::MAMBA2
                            | Arch::FALCON_H1
                            | Arch::GRANITE_HYBRID
                            | Arch::NEMOTRON_H
                            | Arch::NEMOTRON_H_MOE
                    ),
                    groups: if matches!(
                        arch,
                        Arch::MAMBA2
                            | Arch::FALCON_H1
                            | Arch::GRANITE_HYBRID
                            | Arch::NEMOTRON_H
                            | Arch::NEMOTRON_H_MOE
                    ) {
                        int("ssm.group_count", 0, 0)?
                    } else {
                        1
                    },
                    normalize: arch == Arch::JAMBA || int("ssm.dt_b_c_rms", 0, 0)? != 0,
                })
            } else {
                None
            };
            let sparse = arch == Arch::DECI && (heads == 0 || kv == 0);
            if !sparse
                && !ffn_only
                && (heads == 0 || kv == 0 || heads % kv != 0 || heads.checked_mul(width).is_none())
            {
                return Err(bad("GQA"));
            }
            if arch == Arch::MOSHI && heads.checked_mul(width) != Some(d) {
                return Err(bad("Moshi query width"));
            }
            let prefix = format!("blk.{i}");
            // mirrors: src/models/plamo3.cpp. QKV and SwiGLU use packed projections.
            if arch == Arch::PLAMO3 {
                let size = int("attention.value_length", 0, d / h)?;
                let ff = int("feed_forward_length", i, 0)?;
                if ff == 0 || experts != 0 {
                    return Err(bad("PLaMo 3 dense layout"));
                }
                let packed = width
                    .checked_add(size)
                    .and_then(|n| n.checked_mul(kv))
                    .and_then(|n| n.checked_add(heads * width))
                    .ok_or_else(|| bad("PLaMo 3 QKV width"))?;
                w.expect(&format!("{prefix}.attn_qkv.weight"), &[d, packed])?;
                w.expect(
                    &format!("{prefix}.ffn_up.weight"),
                    &[
                        d,
                        ff.checked_mul(2).ok_or_else(|| bad("PLaMo 3 FFN width"))?,
                    ],
                )?;
                w.expect(&format!("{prefix}.ffn_down.weight"), &[ff, d])?;
                if let Some(Value::Array(_, v)) = meta("attention.sliding_window_pattern") {
                    if v.len() != count || int("attention.sliding_window_pattern", i, 2)? > 1 {
                        return Err(bad("PLaMo 3 window mask"));
                    }
                }
            }
            if arch == Arch::COGVLM {
                let ff = int("feed_forward_length", i, 0)?;
                if kv != heads
                    || heads.checked_mul(width) != Some(d)
                    || rot != width
                    || ff == 0
                    || experts != 0
                {
                    return Err(bad("CogVLM geometry"));
                }
                let fused = d.checked_mul(3).ok_or_else(|| bad("CogVLM QKV width"))?;
                for (attn, mlp) in [("attn", "ffn"), ("vis_attn", "vis")] {
                    w.expect(&format!("{prefix}.{attn}_qkv.weight"), &[d, fused])?;
                    w.expect(&format!("{prefix}.{attn}_output.weight"), &[d, d])?;
                    for key in ["gate", "up"] {
                        w.expect(&format!("{prefix}.{mlp}_{key}.weight"), &[d, ff])?;
                    }
                    w.expect(&format!("{prefix}.{mlp}_down.weight"), &[ff, d])?;
                }
            }
            if arch == Arch::TALKIE {
                w.expect(&format!("{prefix}.attn_q_norm.weight"), &[1, heads])?;
                w.expect(&format!("{prefix}.layer_output_scale.weight"), &[1])?;
            }
            // mirrors: src/models/afmoe.cpp
            // mirrors: src/models/laguna.cpp, XS.2 per-head or M.1 per-channel
            if arch == Arch::LAGUNA {
                let dims = &w.get(&format!("{prefix}.attn_gate.weight"))?.dims;
                if dims != &[d, heads] && dims != &[d, heads * width] {
                    return Err(bad("Laguna gate width"));
                }
            }
            if matches!(arch, Arch::AFMOE | Arch::MINICPM5_MOE) {
                w.expect(&format!("{prefix}.attn_gate.weight"), &[d, heads * width])?;
            }
            let msa = if arch == Arch::MINIMAX_M3
                && int(
                    "attention.indexer.types",
                    i,
                    usize::from(i >= int("leading_dense_block_count", 0, 0)?),
                )? != 0
            {
                let size = int("attention.indexer.key_length", 0, 0)?;
                let block = int("attention.indexer.block_size", 0, 0)?;
                let top = int("attention.indexer.top_k", 0, 0)?;
                let local = int("attention.indexer.local_blocks", 0, 0)?;
                if size < rot
                    || block == 0
                    || top == 0
                    || int("attention.indexer.head_count", 0, 0)? != kv
                {
                    return Err(bad("MiniMax indexer geometry"));
                }
                for (kind, num) in [("q", kv), ("k", 1)] {
                    w.expect(
                        &format!("{prefix}.indexer.{kind}_proj.weight"),
                        &[
                            d,
                            size.checked_mul(num).ok_or_else(|| bad("indexer width"))?,
                        ],
                    )?;
                    w.expect(&format!("{prefix}.indexer.{kind}_norm.weight"), &[size])?;
                }
                Some(msa::Index {
                    width: size,
                    block,
                    top,
                    local,
                })
            } else {
                None
            };
            if taps != 0 {
                w.expect(&format!("{prefix}.shortconv.conv.weight"), &[taps, d])?;
                w.expect(
                    &format!("{prefix}.shortconv.in_proj.weight"),
                    &[d, d.checked_mul(3).ok_or_else(|| bad("shortconv width"))?],
                )?;
                w.expect(&format!("{prefix}.shortconv.out_proj.weight"), &[d, d])?;
            }
            let lfm_post =
                arch == Arch::LFM3 && w.has(&format!("{prefix}.post_attention_norm.weight"));
            if arch == Arch::LFM3 {
                if lfm_post != w.has(&format!("{prefix}.post_ffw_norm.weight")) {
                    return Err(bad("LFM3 post norms"));
                }
                if taps == 0 {
                    w.expect(&format!("{prefix}.attn_gate.weight"), &[d, heads])?;
                }
            }
            if let Some(router) = &router {
                router.validate(
                    &w,
                    &prefix,
                    d,
                    heads.checked_mul(width).ok_or_else(|| bad("heads"))?,
                    kv.checked_mul(width).ok_or_else(|| bad("kv"))?,
                    int("feed_forward_length", i, 0)?,
                )?;
            }
            // mirrors: src/models/llama4.cpp::load_arch_hparams
            let llama4 = arch == Arch::LLAMA4;
            // mirrors: src/models/ernie4-5-moe.cpp
            let step = if maion || llama4 || arch == Arch::ERNIE4_5_MOE {
                int("interleave_moe_layer_step", 0, 0)?
            } else {
                1
            };
            if arch == Arch::ERNIE4_5_MOE
                && (step == 0 || int("expert_feed_forward_length", i, 0)? == 0)
            {
                return Err(bad("ERNIE expert layout"));
            }
            let routed = (!(deep
                || matches!(
                    arch,
                    Arch::FLINT
                        | Arch::LAGUNA
                        | Arch::ERGO
                        | Arch::AFMOE
                        | Arch::COHERE2MOE
                        | Arch::MINICPM5_MOE
                        | Arch::MINIMAX_M3
                        | Arch::DOTS1
                        | Arch::EXAONE_MOE
                        | Arch::BAILINGMOE2
                        | Arch::DEEPSEEK
                        | Arch::DEEPSEEK2OCR
                        | Arch::GLM4_MOE
                        | Arch::ERNIE4_5_MOE
                        | Arch::LFM2MOE
                ))
                || i >= int("leading_dense_block_count", 0, 0)?)
                && used > 0
                && step != 0
                && (i + 1) % step == 0;
            let swa = llama4 && int("attention.sliding_window", 0, LLAMA4_CHUNK)? != 0;
            let pattern = "attention.sliding_window_pattern";
            // mirrors: src/models/openai-moe.cpp, alternating local and full attention
            let period = int(
                pattern,
                i,
                if arch == Arch::OPENAI_MOE {
                    2
                } else if arch == Arch::PLAMO3 {
                    8
                } else {
                    4
                },
            )?;
            let local_pattern = if matches!(meta(pattern), Some(Value::Array(..))) {
                period != 0
            } else {
                period == 0 || (i + 1) % period != 0
            };
            // mirrors: src/models/smallthinker.cpp, dense-first SWA and independent RoPE schedule
            let small_swa =
                arch == Arch::SMALLTHINKER && int("attention.sliding_window", 0, 0)? > 0;
            let full_first_local = if matches!(meta(pattern), Some(Value::Array(..))) {
                period != 0
            } else {
                period == 0 || i % period != 0
            };
            let small_local = small_swa && full_first_local;
            let laguna_local = arch == Arch::LAGUNA
                && int("attention.sliding_window", 0, 0)? > 0
                && full_first_local;
            let chunk = swa && local_pattern;
            let cohere_local = arch == Arch::COHERE2 && local_pattern
                || arch == Arch::COHERE2MOE && full_first_local;
            let rope = !llama4
                || int(
                    "attention.rope_pattern",
                    i,
                    usize::from(!swa || (i + 1) % 4 != 0),
                )? != 0;
            let exa_local =
                (arch == Arch::EXAONE4 && count == 64 || arch == Arch::EXAONE_MOE) && local_pattern;
            let mixed_local = laguna_local || interleaved && local_pattern;
            let af_local = (spark || matches!(arch, Arch::PLAMO3 | Arch::MELLUM | Arch::AFMOE))
                && int("attention.sliding_window", 0, 0)? > 0
                && local_pattern;
            let openai_local = arch == Arch::OPENAI_MOE && local_pattern;
            let base = if mixed_local
                || af_local
                || openai_local
                || chunk
                || small_local
                || exa_local
                || cohere_local && arch == Arch::COHERE2
            {
                float(
                    "rope.freq_base_swa",
                    if arch == Arch::PLAMO3 { 10000. } else { base },
                )?
            } else {
                base
            };
            let routed = routed
                && ((!four && arch != Arch::JAMBA)
                    || w.has(&format!("{prefix}.ffn_gate_inp.weight")));
            let routed = if interleaved {
                let has_router = w.has(&format!("{prefix}.ffn_gate_inp.weight"));
                if has_router && used == 0 {
                    return Err(bad("missing expert count"));
                }
                has_router
            } else if arch == Arch::NOMIC_BERT_MOE {
                w.has(&format!("{prefix}.ffn_gate_inp.weight"))
            } else {
                routed
            };
            // mirrors: src/models/nemotron-h.cpp::load_arch_tensors
            let routed = if arch == Arch::NEMOTRON_H_MOE {
                ffn_only
            } else {
                routed
            };
            let experts_used = if maion || arch == Arch::NEMOTRON_H_MOE {
                int("expert_used_count", i, 0)?
            } else {
                used
            };
            // mirrors: src/models/ergo.cpp and src/models/maion-coder.cpp tensor layouts.
            if ergo {
                for key in ["attn_resid_scale", "ffn_resid_scale"] {
                    w.expect(&format!("{prefix}.{key}.weight"), &[d])?;
                }
                if routed {
                    let n = int("expert_feed_forward_length", i, 0)?;
                    let shared = int("expert_shared_feed_forward_length", 0, 0)?;
                    if n == 0 {
                        return Err(bad("Ergo expert width"));
                    }
                    w.expect(&format!("{prefix}.ffn_gate_inp.weight"), &[d, experts])?;
                    w.expect(&format!("{prefix}.exp_probs_b.bias"), &[experts])?;
                    w.expect(&format!("{prefix}.ffn_up_exps.weight"), &[d, n, experts])?;
                    w.expect(&format!("{prefix}.ffn_down_exps.weight"), &[n, d, experts])?;
                    w.expect(&format!("{prefix}.ffn_post_exp_norm.weight"), &[d, experts])?;
                    w.expect(&format!("{prefix}.ffn_up_shexp.weight"), &[d, shared])?;
                    w.expect(&format!("{prefix}.ffn_down_shexp.weight"), &[shared, d])?;
                    w.expect(&format!("{prefix}.ffn_post_shexp_norm.weight"), &[d])?;
                } else {
                    let n = int("feed_forward_length", i, 0)?;
                    w.expect(&format!("{prefix}.ffn_up.weight"), &[d, n])?;
                    w.expect(&format!("{prefix}.ffn_down.weight"), &[n, d])?;
                }
            } else if maion {
                let latent = int("moe_latent_size", 0, 0)?;
                if routed {
                    let n = int("expert_feed_forward_length", i, 0)?;
                    if n == 0 || experts_used == 0 {
                        return Err(bad("Maion expert width or active count"));
                    }
                    w.expect(&format!("{prefix}.ffn_gate_inp.weight"), &[d, experts])?;
                    w.expect(&format!("{prefix}.ffn_latent_down.weight"), &[d, latent])?;
                    w.expect(&format!("{prefix}.ffn_latent_up.weight"), &[latent, d])?;
                    for key in ["gate", "up"] {
                        w.expect(
                            &format!("{prefix}.ffn_{key}_exps.weight"),
                            &[latent, n, experts],
                        )?;
                    }
                    w.expect(
                        &format!("{prefix}.ffn_down_exps.weight"),
                        &[n, latent, experts],
                    )?;
                } else {
                    let n = int("feed_forward_length", i, 0)?;
                    for key in ["gate", "up"] {
                        w.expect(&format!("{prefix}.ffn_{key}.weight"), &[d, n])?;
                    }
                    w.expect(&format!("{prefix}.ffn_down.weight"), &[n, d])?;
                }
            } else if routed && arch == Arch::NEMOTRON_H_MOE {
                let used = experts_used;
                let gate = format!("{prefix}.ffn_gate_inp.weight");
                let count = w
                    .get(&gate)?
                    .dims
                    .get(1)
                    .copied()
                    .ok_or_else(|| bad(&gate))?;
                if used == 0 || count < used || count > experts {
                    return Err(bad("Nemotron expert count"));
                }
                let ff = int("feed_forward_length", i, 0)?;
                let n = int("expert_feed_forward_length", i, 0)?;
                let n = if n == 0 { ff / used } else { n };
                let shared = int("expert_shared_feed_forward_length", 0, 0)?;
                let latent = int("moe_latent_size", 0, 0)?;
                let has_down = w.has(&format!("{prefix}.ffn_latent_down.weight"));
                if has_down != w.has(&format!("{prefix}.ffn_latent_up.weight"))
                    || has_down != (latent > 0)
                {
                    return Err(bad("Nemotron latent projections"));
                }
                let width = if has_down {
                    w.expect(&format!("{prefix}.ffn_latent_down.weight"), &[d, latent])?;
                    w.expect(&format!("{prefix}.ffn_latent_up.weight"), &[latent, d])?;
                    latent
                } else {
                    d
                };
                w.expect(&gate, &[d, count])?;
                w.expect(&format!("{prefix}.exp_probs_b.bias"), &[count])?;
                w.expect(&format!("{prefix}.ffn_up_exps.weight"), &[width, n, count])?;
                w.expect(
                    &format!("{prefix}.ffn_down_exps.weight"),
                    &[n, width, count],
                )?;
                w.expect(&format!("{prefix}.ffn_up_shexp.weight"), &[d, shared])?;
                w.expect(&format!("{prefix}.ffn_down_shexp.weight"), &[shared, d])?;
            } else if routed && arch != Arch::NOMIC_BERT_MOE {
                let ff = int("feed_forward_length", i, 0)?;
                let n = if arch == Arch::COHERE2MOE && int("expert_feed_forward_length", i, 0)? == 0
                {
                    ff
                } else if matches!(arch, Arch::MELLUM | Arch::LLADA_MOE | Arch::RND1) {
                    match int("expert_feed_forward_length", i, 0)? {
                        0 => ff / used,
                        n => n,
                    }
                } else if matches!(
                    arch,
                    Arch::LLAMA
                        | Arch::HUNYUAN_MOE
                        | Arch::DBRX
                        | Arch::PHIMOE
                        | Arch::ARCTIC
                        | Arch::OLMOE
                        | Arch::JAMBA
                        | Arch::GRANITE_MOE
                        | Arch::GRANITE_HYBRID
                        | Arch::GRANITE_SWA
                ) {
                    ff
                } else {
                    int(
                        "expert_feed_forward_length",
                        i,
                        if grok { ff } else { ff / used },
                    )?
                };
                if hybrid_mla {
                    let override_width = if arch == Arch::BAILINGMOE3 {
                        int("expert_shared_feed_forward_length", 0, 0)?
                    } else {
                        0
                    };
                    let shared = if override_width > 0 {
                        override_width
                    } else {
                        n.checked_mul(int("expert_shared_count", 0, 0)?.max(1))
                            .ok_or_else(|| bad("shared width"))?
                    };
                    for (key, a, b) in [("up", d, shared), ("gate", d, shared), ("down", shared, d)]
                    {
                        w.expect(&format!("{prefix}.ffn_{key}_shexp.weight"), &[a, b])?;
                    }
                }
                if matches!(
                    arch,
                    Arch::LAGUNA | Arch::AFMOE | Arch::MINICPM5_MOE | Arch::MINIMAX_M3
                ) || is_bienenelfe
                    || glm
                    || hybrid_mla
                    || matches!(arch, Arch::LFM2MOE | Arch::MINIMAX_M2)
                {
                    w.expect(&format!("{prefix}.exp_probs_b.bias"), &[experts])?;
                }
                if arch == Arch::DEEPSEEK || router_shared {
                    // Hunyuan and EXAONE store the combined width. BailingMoE2 stores it per expert.
                    let combined = is_bienenelfe
                        || matches!(
                            arch,
                            Arch::COHERE2MOE
                                | Arch::LAGUNA
                                | Arch::FLINT
                                | Arch::STEP35
                                | Arch::HUNYUAN_MOE
                                | Arch::EXAONE_MOE
                        );
                    let width = if combined || arch == Arch::BAILINGMOE2 {
                        int("expert_shared_feed_forward_length", 0, 0)?
                    } else {
                        0
                    };
                    let copies = if matches!(arch, Arch::LAGUNA | Arch::COHERE2MOE) && width == 0 {
                        int("expert_shared_count", 0, 1)?
                    } else if combined {
                        1
                    } else {
                        int("expert_shared_count", 0, 0)?
                    };
                    let shared = (if width == 0 { n } else { width })
                        .checked_mul(copies)
                        .filter(|n| *n > 0)
                        .ok_or_else(|| bad("shared expert width"))?;
                    for (key, a, b) in [("gate", d, shared), ("up", d, shared), ("down", shared, d)]
                    {
                        w.expect(&format!("{prefix}.ffn_{key}_shexp.weight"), &[a, b])?;
                    }
                }
                for (key, a, b) in [("gate", d, n), ("up", d, n), ("down", n, d)] {
                    if key != "down"
                        && matches!(arch, Arch::COHERE2MOE | Arch::CLOVER_MOE)
                        && w.has(&format!("{prefix}.ffn_gate_up_exps.weight"))
                    {
                        w.expect(
                            &format!("{prefix}.ffn_gate_up_exps.weight"),
                            &[
                                d,
                                n.checked_mul(2).ok_or_else(|| bad("expert width"))?,
                                experts,
                            ],
                        )?;
                        continue;
                    }
                    w.expect(&format!("{prefix}.ffn_{key}_exps.weight"), &[a, b, experts])?;
                    if arch == Arch::OPENAI_MOE {
                        w.expect(&format!("{prefix}.ffn_{key}_exps.bias"), &[b, experts])?;
                    }
                    if llama4 {
                        w.expect(&format!("{prefix}.ffn_{key}_shexp.weight"), &[a, b])?;
                    }
                }
                w.expect(&format!("{prefix}.ffn_gate_inp.weight"), &[d, experts])?;
            }
            if matches!(arch, Arch::FLINT | Arch::OPENAI_MOE | Arch::GRANITE_SWA) {
                w.expect(&format!("{prefix}.attn_sinks.weight"), &[heads])?;
            }
            if routed
                && matches!(
                    arch,
                    Arch::GRANITE_MOE
                        | Arch::GRANITE_SWA
                        | Arch::GRANITE_HYBRID
                        | Arch::ERNIE4_5_MOE
                )
            {
                let shared = int("expert_shared_feed_forward_length", 0, 0)?;
                if shared != 0 {
                    let up = if arch == Arch::GRANITE_SWA {
                        shared
                            .checked_mul(2)
                            .ok_or_else(|| bad("shared expert width"))?
                    } else {
                        w.expect(&format!("{prefix}.ffn_gate_shexp.weight"), &[d, shared])?;
                        shared
                    };
                    w.expect(&format!("{prefix}.ffn_up_shexp.weight"), &[d, up])?;
                    w.expect(&format!("{prefix}.ffn_down_shexp.weight"), &[shared, d])?;
                }
            }
            if arch == Arch::CLOVER_MOE {
                let shared = int("expert_shared_count", 0, 0)? > 0;
                if shared {
                    let n = int("expert_shared_feed_forward_length", 0, 0)?;
                    if n == 0 {
                        return Err(bad("Clover shared width"));
                    }
                    w.expect(&format!("{prefix}.ffn_gate_inp_shexp.weight"), &[d])?;
                    for (key, a, b) in [("gate", d, n), ("up", d, n), ("down", n, d)] {
                        w.expect(&format!("{prefix}.ffn_{key}_shexp.weight"), &[a, b])?;
                    }
                } else if w.has(&format!("{prefix}.ffn_up_shexp.weight")) {
                    return Err(bad("unexpected Clover shared expert"));
                }
            }
            let delta = if matches!(
                arch,
                Arch::QWEN35 | Arch::CLOVER_MOE | Arch::QWEN35MOE | Arch::QWEN3NEXT
            ) {
                let interval =
                    if arch == Arch::CLOVER_MOE && meta("attention.recurrent_layers").is_some() {
                        1
                    } else {
                        int("full_attention_interval", 0, 4)?
                    };
                if interval == 0 {
                    return Err(bad("full_attention_interval"));
                }
                if int(
                    "attention.recurrent_layers",
                    i,
                    usize::from((i + 1) % interval != 0),
                )? != 0
                {
                    Some(delta::Delta {
                        size: int("ssm.state_size", 0, 0)?,
                        groups: int("ssm.group_count", 0, 0)?,
                        heads: int("ssm.time_step_rank", 0, 0)?,
                        kernel: int("ssm.conv_kernel", 0, 0)?,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            let window = dense.get(i).and_then(|v| v.window).unwrap_or_default() as usize;
            let base = dense.get(i).and_then(|v| v.rope_base).unwrap_or(base);
            // mirrors: src/models/gemma4.cpp::load_arch_hparams
            let (window, base) = if arch == Arch::MODERN_BERT && i % 3 != 0 {
                (
                    int("attention.sliding_window", 0, 0)?,
                    float("rope.freq_base_swa", 10000.)?,
                )
            } else {
                (window, base)
            };
            // mirrors: src/models/lfm2.cpp and lfm3.cpp
            let (window, base) = if (local_rope || arch == Arch::LFM3) && int(pattern, i, 0)? != 0 {
                let n = int("attention.sliding_window", 0, 0)?;
                if n == 0 {
                    return Err(bad("LFM3 window"));
                }
                (
                    n,
                    if is_bienenelfe || maion {
                        base
                    } else {
                        float("rope.freq_base_swa", base)?
                    },
                )
            } else if arch == Arch::LFM2 && taps == 0 {
                (int("attention.sliding_window", 0, 0)?, base)
            } else {
                (window, base)
            };
            // mirrors: src/models/granite-swa.cpp
            let window = if small_local {
                4096
            } else if arch == Arch::MOSHI
                || mixed_local
                || ergo && local_pattern
                || af_local
                || openai_local
                || exa_local
                || cohere_local
                || matches!(arch, Arch::FLINT | Arch::GRANITE_SWA) && int(pattern, i, 0)? != 0
            {
                let n = int("attention.sliding_window", 0, 0)?;
                if n == 0 {
                    return Err(bad("attention.sliding_window"));
                }
                n
            } else {
                window
            };
            let local = four && int("attention.sliding_window_pattern", i, 0)? != 0;
            let source = if four && i >= owners {
                Some(owners - if local { 2 } else { 1 })
            } else {
                None
            };
            // mirrors: src/models/domyn-edge.cpp. Local heads retain the global RoPE base.
            let (width, rot, window) = if arch == Arch::DOMYN_EDGE {
                let size = int("attention.key_length_swa", i, width)?;
                let dims = int("rope.dimension_count_swa", i, 0)?;
                let span = int("attention.sliding_window", 0, 0)?;
                if span == 0
                    || dims == 0
                    || dims % 2 != 0
                    || dims > size
                    || size != int("attention.value_length_swa", i, size)?
                    || size.checked_mul(heads).is_none()
                {
                    return Err(bad("Domyn Edge local attention geometry"));
                }
                if int(pattern, i, 0)? != 0 {
                    (size, dims, span)
                } else {
                    (width, rot, 0)
                }
            } else {
                (width, rot, window)
            };
            let (width, rot, window, base) = if local {
                let size = int("attention.key_length_swa", i, width)?;
                if size == 0
                    || size % 2 != 0
                    || size != int("attention.value_length_swa", i, size)?
                    || size.checked_mul(heads).is_none()
                {
                    return Err(bad("SWA width"));
                }
                (
                    size,
                    size,
                    int("attention.sliding_window", 0, 0)?,
                    float("rope.freq_base_swa", 10000.)?,
                )
            } else {
                (width, rot, window, base)
            };
            if let Some(j) = source {
                let owner: &Layer = &layers[j];
                if owner.kv != kv || owner.width != width || owner.window != window {
                    return Err(bad("shared KV layout"));
                }
            }
            let rope = rope
                && (!ergo || local_pattern)
                && (!local_rope || int(pattern, i, 0)? != 0)
                && (arch != Arch::COHERE2MOE
                    || cohere_local
                    || i < int("leading_dense_block_count", 0, 0)?)
                && (arch != Arch::AFMOE || (i + 1) % 4 != 0)
                && (!small_swa || count == 4 || i % 4 != 0)
                && (arch != Arch::EXAONE_MOE || exa_local)
                && (arch != Arch::COHERE2 || cohere_local)
                && !(arch == Arch::SMOLLM3 && i % 4 == 3)
                && (!matches!(arch, Arch::DOMYN_EDGE | Arch::FLINT | Arch::GRANITE_SWA)
                    || int("attention.rope_pattern", i, 1)? != 0)
                && !(matches!(
                    arch,
                    Arch::GRANITE | Arch::GRANITE_SWITCH | Arch::GRANITE_HYBRID
                ) && int("rope.scaling.finetuned", 0, 1)? == 0);
            let mut ada = vec![];
            if arch == Arch::MISTRAL3 && w.has(&format!("{prefix}.ffn_norm_ada_down.weight")) {
                let delay = int("realtime_delay_tokens", 0, 0)? as f64;
                let mut cond = vec![0.; d];
                for j in 0..d / 2 {
                    let angle = 10000f64.powf(-(j as f64) / (d / 2) as f64) * delay;
                    cond[j] = angle.cos() as f32;
                    cond[d / 2 + j] = angle.sin() as f32;
                }
                let mut low = w.linear(&format!("{prefix}.ffn_norm_ada_down"), &cond, None)?;
                for a in &mut low {
                    *a = encoder::gelu_erf(*a)
                }
                ada = w.linear(&format!("{prefix}.ffn_norm_ada_up"), &low, None)?;
                if ada.len() != d {
                    return Err(bad("adaptive normalization"));
                }
            }
            // mirrors: src/models/apertus.cpp. These GGUF keys have no architecture prefix.
            let xielu = if arch == Arch::APERTUS {
                let param = |key: &str| {
                    let value = f.metadata.iter().find(|e| e.0 == key).map(|e| &e.1);
                    match match value {
                        Some(Value::Array(_, v)) if v.len() == count => v.get(i),
                        v => v,
                    } {
                        Some(Value::F32(x)) if x.is_finite() => Ok(*x),
                        _ => Err(bad(key)),
                    }
                };
                Some([
                    param("xielu.alpha_n")?,
                    param("xielu.alpha_p")?,
                    param("xielu.beta")?,
                    param("xielu.eps")?,
                ])
            } else {
                None
            };
            let expert_limit = |key: &str| {
                if !matches!(arch, Arch::MAPLE | Arch::STEP35 | Arch::BAILINGMOE3) {
                    return Ok(0.);
                }
                let value = match meta(key) {
                    Some(Value::Array(_, v)) if v.len() == count => v.get(i),
                    v => v,
                };
                match value {
                    None => Ok(0.),
                    Some(Value::F32(v)) if v.is_finite() => Ok(*v),
                    _ => Err(bad(key)),
                }
            };
            let kv = if arch == Arch::RWKV6QWEN2 {
                let groups = int("attention.head_count_kv", i, 0)?;
                let heads = d / wkv;
                if groups == 0 {
                    heads
                } else if heads % groups == 0 {
                    groups
                } else {
                    return Err(bad("RWKV6Qwen2 KV heads"));
                }
            } else {
                kv
            };
            let rot = if mixed_local {
                int("rope.dimension_count_swa", 0, rot)?
            } else if arch == Arch::STEP35 {
                rot / 2
            } else {
                rot
            };
            if (interleaved || laguna_local) && (rot == 0 || rot % 2 != 0 || rot > width) {
                return Err(bad("rotary dimensions"));
            }
            if spark || arch == Arch::STEP35 && w.has(&format!("{prefix}.attn_gate.weight")) {
                w.expect(&format!("{prefix}.attn_gate.weight"), &[d, heads])?;
            }
            let (value_width, value_scale) = if matches!(arch, Arch::MIMO2 | Arch::PLAMO3) {
                let size = int("attention.value_length", 0, d / h)?;
                if size == 0 {
                    return Err(bad("value length"));
                }
                w.expect(
                    &format!("{prefix}.attn_output.weight"),
                    &[
                        size.checked_mul(heads).ok_or_else(|| bad("value width"))?,
                        d,
                    ],
                )?;
                let scale = match meta("attention.value_scale") {
                    None | Some(Value::F32(0.)) => 1.,
                    Some(Value::F32(v)) if v.is_finite() => *v,
                    _ => return Err(bad("attention.value_scale")),
                };
                (size, if arch == Arch::PLAMO3 { 1. } else { scale })
            } else {
                (width, 1.)
            };
            layers.push(Layer {
                normalize_after: normalize_loops && i + 1 == count && slot + 1 < slots,
                yarn: yarn.filter(|_| window == 0),
                value_width,
                value_scale,
                msa,
                swiglu_limits: [
                    expert_limit("swiglu_clamp_shexp")?,
                    expert_limit("swiglu_clamp_exp")?,
                ],
                kda,
                xielu,
                ada,
                skip_ff: arch == Arch::DECI && int("feed_forward_length", i, 0)? == 0,
                ssm,
                width,
                rot,
                source,
                full_indexer,
                taps,
                lfm_post,
                window,
                delta,
                prefix,
                heads,
                kv,
                routed,
                experts_used,
                chunk,
                rope,
                base,
            });
        }
        // Each KV owner evicts rows according to its own window.
        let bounded = layers.iter().any(|l| l.taps > 0 || l.chunk)
            || matches!(
                arch,
                Arch::MOSHI
                    | Arch::FLINT
                    | Arch::GRANITE_SWA
                    | Arch::OPENAI_MOE
                    | Arch::MIMO2
                    | Arch::STEP35
                    | Arch::GEMMA2
                    | Arch::GEMMA3
                    | Arch::GEMMA4
                    | Arch::PLAMO3
                    | Arch::SPARK2_5
                    | Arch::DOMYN_EDGE
                    | Arch::MAPLE
                    | Arch::BIENENELFE1
                    | Arch::KOLIBRI1
                    | Arch::MAION_CODER
                    | Arch::ERGO
            ) && layers.iter().any(|l| l.window > 0);
        // A recurrent buffer needs one current state and the last K-1
        // convolution inputs. Falcon-H1 keeps its SSM buffers after all KV layers.
        let mut recurrent_limits = Vec::new();
        if rwkv
            || layers
                .iter()
                .any(|l| l.ssm.is_some() || l.delta.is_some() || l.kda.is_some())
        {
            if arch == Arch::FALCON_H1 {
                recurrent_limits.resize(layers.len(), None);
            }
            recurrent_limits.extend(layers.iter().map(|l| {
                if rwkv {
                    return Some(1);
                }
                l.ssm
                    .as_ref()
                    .map(|s| s.kernel)
                    .or_else(|| l.delta.as_ref().map(|d| d.kernel))
                    .or_else(|| l.kda.as_ref().map(|k| k.taps))
                    .map(|kernel| kernel.saturating_sub(1).max(1))
            }));
        }
        Ok(Self {
            bounded,
            recurrent_limits,
            text_rope_sections,
            residual,
            temperature,
            floor,
            parallel: arch == Arch::GPTNEOX && int("use_parallel_residual", 0, 0)? != 0,
            alibi: if matches!(arch, Arch::BLOOM | Arch::REFACT)
                || arch == Arch::BAICHUAN && count == 40
            {
                8.
            } else if matches!(arch, Arch::MPT | Arch::JAIS) {
                limit("attention.max_alibi_bias")?
            } else {
                0.
            },
            wkv,
            rescale,
            clamp,
            embedding_scale,
            logit_scale,
            mla,
            gemma,
            post: post
                || arch == Arch::PLAMO3
                || ergo
                || maion
                || is_bienenelfe
                || arch == Arch::DOMYN_EDGE,
            attn_cap,
            final_cap,
            scale,
            w,
            arch,
            layers,
            context,
            router_sigmoid,
            router_shared,
            router_normalize: (!configurable
                && !matches!(arch, Arch::MELLUM | Arch::NEMOTRON_H_MOE))
                || int("expert_weights_norm", 0, usize::from(arch == Arch::MELLUM))? != 0,
            expert_scale: if matches!(arch, Arch::DEEPSEEK | Arch::NEMOTRON_H_MOE)
                || configurable && !is_bienenelfe
            {
                float("expert_weights_scale", 1.)?
            } else {
                1.
            },
            router,
            deepstack,
            per,
            kq_norm: arch == Arch::LLAMA4 && experts != 128,
            swin: arch == Arch::CHAMELEON && int("swin_norm", 0, 0)? != 0,
            decision_eps,
            eps,
            cohere_ln,
            used,
        })
    }
    pub(crate) fn session(&self, flash: bool) -> Session<'_> {
        Session {
            routes: vec![],
            positions: vec![],
            replay_inputs: vec![],
            g: self,
            flash,
            cache: (0..self.layers.len() * if self.arch == Arch::FALCON_H1 { 2 } else { 1 })
                .map(|_| VecDeque::new())
                .collect(),
        }
    }
    pub(crate) fn greedy(&self, prompt: &[usize], steps: usize, flash: bool) -> Result<Vec<usize>> {
        if prompt.is_empty()
            || prompt.len() > self.context
            || steps > self.context - prompt.len() + 1
        {
            return Err(Error::new(ErrorKind::InvalidInput, "generation length"));
        }
        let mut s = self.session(flash);
        let mut logits = s.extend(prompt)?;
        let mut out = vec![];
        for i in 0..steps {
            let mut best = 0;
            for j in 1..logits.len() {
                if logits[j] > logits[best] {
                    best = j
                }
            }
            out.push(best);
            if i + 1 < steps {
                logits = s.decode(best)?
            }
        }
        Ok(out)
    }
    fn norm(&self, name: &str, mut x: Vec<f32>) -> Result<Vec<f32>> {
        // mirrors: src/models/olmo.cpp (parameter-free LayerNorm)
        // mirrors: src/models/talkie.cpp, parameter-free RMS normalization
        if self.arch == Arch::TALKIE {
            unit_rms(&mut x, self.eps, 1.);
            return Ok(x);
        }
        if self.arch == Arch::OLMO {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            for a in &mut x {
                *a -= mean
            }
            let scale = (dot(&x, &x) / x.len() as f32 + self.eps).sqrt().recip();
            for a in &mut x {
                *a *= scale
            }
            return Ok(x);
        }
        let w = if self.arch == Arch::FALCON_H1 && name.ends_with(".ffn_norm")
            || self.arch == Arch::PLAMO3
                && (name.ends_with(".post_attention_norm") || name.ends_with(".post_ffw_norm"))
        {
            self.w.expect(name, &[x.len()])?
        } else {
            self.w.expect(&format!("{name}.weight"), &[x.len()])?
        };
        // mirrors: src/models/phi2.cpp and gpt2.cpp
        if self.cohere_ln
            || matches!(
                self.arch,
                Arch::STARCODER
                    | Arch::STARCODER2
                    | Arch::CODESHELL
                    | Arch::ORION
                    | Arch::COMMAND_R
                    | Arch::COHERE2
                    | Arch::JAIS2
                    | Arch::JAIS
                    | Arch::NEMOTRON
                    | Arch::BLOOM
                    | Arch::STABLELM
                    | Arch::GPT2
                    | Arch::PHI2
                    | Arch::DBRX
                    | Arch::RWKV6
                    | Arch::RWKV7
                    | Arch::GPTNEOX
                    | Arch::FALCON
                    | Arch::MPT
            )
        {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            for v in &mut x {
                *v -= mean
            }
            rms(&mut x, self.eps, w);
            if !matches!(
                self.arch,
                Arch::DBRX | Arch::COMMAND_R | Arch::COHERE2 | Arch::COHERE2MOE
            ) && (self.arch != Arch::MPT || self.w.has(&format!("{name}.bias")))
            {
                let bias = self.w.expect(&format!("{name}.bias"), &[x.len()])?;
                add(&mut x, bias)?;
            }
        } else {
            rms(&mut x, self.eps, w);
            // mirrors: src/models/phimoe.cpp and phi3.cpp
            if self.arch == Arch::RWKV6QWEN2 && name == "output_norm" {
                if let Some(b) = self.w.optional("output_norm.bias", x.len())? {
                    add(&mut x, b)?;
                }
            }
            if self.arch == Arch::PHIMOE {
                add(&mut x, self.w.expect(&format!("{name}.bias"), &[w.len()])?)?;
            }
        }
        Ok(x)
    }
    // mirrors: src/models/llama.cpp, qwen2.cpp, qwen3.cpp, qwen3moe.cpp
    fn rotate(&self, x: &mut [f32], name: &str, pos: usize, l: &Layer) -> Result<()> {
        self.rotate_width(x, name, pos, l, l.width)
    }
    fn rotate_width(
        &self,
        x: &mut [f32],
        name: &str,
        pos: usize,
        l: &Layer,
        width: usize,
    ) -> Result<()> {
        // mirrors: src/models/baichuan.cpp, bloom.cpp, refact.cpp and starcoder.cpp
        if matches!(
            self.arch,
            Arch::GPT2
                | Arch::JAIS
                | Arch::JAMBA
                | Arch::NEMOTRON_H
                | Arch::NEMOTRON_H_MOE
                | Arch::MPT
                | Arch::BLOOM
                | Arch::REFACT
                | Arch::STARCODER
        ) || self.arch == Arch::BAICHUAN && self.layers.len() != 32
        {
            return Ok(());
        }
        let factors = if matches!(self.arch, Arch::LLADA | Arch::COGVLM)
            || matches!(self.arch, Arch::GEMMA4 | Arch::LFM3) && l.window > 0
        {
            None
        } else if self.arch == Arch::STEP35 && self.w.has("rope_freqs.weight") {
            Some(
                self.w
                    .get("rope_freqs.weight")?
                    .data
                    .get(..l.rot / 2)
                    .ok_or_else(|| bad("rope frequency count"))?,
            )
        } else {
            self.w.optional("rope_freqs.weight", l.rot / 2)?
        };
        for head in x.chunks_exact_mut(width) {
            if matches!(
                self.arch,
                Arch::GEMMA_EMBEDDING
                    | Arch::GEMMA4
                    | Arch::GEMMA3
                    | Arch::PLAMO3
                    | Arch::QWEN3
                    | Arch::VLLM_DECISION2
                    | Arch::OPENELM
                    | Arch::LFM2
                    | Arch::LFM2MOE
                    | Arch::LFM3
                    | Arch::AFMOE
                    | Arch::MINIMAX_M3
                    | Arch::DOTS1
                    | Arch::EXAONE_MOE
                    | Arch::EXAONE4
                    | Arch::BAILINGMOE2
                    | Arch::APERTUS
                    | Arch::QWEN3TTS
                    | Arch::QWEN3VL
                    | Arch::MELLUM
                    | Arch::LAGUNA
                    | Arch::FLINT
                    | Arch::MAPLE
                    | Arch::ERGO
                    | Arch::MAION_CODER
                    | Arch::BIENENELFE1
                    | Arch::KOLIBRI1
                    | Arch::QWEN3MOE
                    | Arch::LLADA_MOE
                    | Arch::RND1
                    | Arch::QWEN3VLMOE
                    | Arch::CLOVER_MOE
                    | Arch::QWEN35MOE
                    | Arch::QWEN3NEXT
                    | Arch::QWEN35
            ) || matches!(self.arch, Arch::STEP35 | Arch::GLM4_MOE) && self.w.has(name)
            {
                rms(head, self.eps, self.w.expect(name, &[width])?)
            }
            if !l.rope {
                continue;
            }
            for j in 0..l.rot / 2 {
                let (a, b) = if matches!(
                    self.arch,
                    Arch::BAILINGMOE
                        | Arch::MOSHI
                        | Arch::ERGO
                        | Arch::LLAMA
                        | Arch::MAINCODER
                        | Arch::CHAMELEON
                        | Arch::NANBEIGE
                        | Arch::LLAMA_EMBED
                        | Arch::LLADA
                        | Arch::LLAMA4
                        | Arch::NEO_BERT
                        | Arch::DECI
                        | Arch::BAICHUAN
                        | Arch::XVERSE
                        | Arch::ARCTIC
                        | Arch::CHATGLM
                        | Arch::ERNIE4_5
                        | Arch::ERNIE4_5_MOE
                        | Arch::GLM4
                        | Arch::DEEPSEEK
                        | Arch::COMMAND_R
                        | Arch::COHERE2
                        | Arch::COHERE2MOE
                        | Arch::ARCEE
                        | Arch::OLMO
                        | Arch::MINICPM
                        | Arch::GRANITE
                        | Arch::GRANITE_SWITCH
                        | Arch::GRANITE_MOE
                        | Arch::GRANITE_HYBRID
                        | Arch::GRANITE_SWA
                        | Arch::INTERNLM2
                        | Arch::SMOLLM3
                        | Arch::MISTRAL3
                ) {
                    (2 * j, 2 * j + 1)
                } else {
                    (j, j + l.rot / 2)
                };
                // mirrors: ggml_mrope_cache_init repeats the section schedule.
                if self
                    .text_rope_sections
                    .is_some_and(|(period, start)| j % period >= start)
                {
                    continue;
                }
                let theta = pos as f32 * l.base.powf(-2. * j as f32 / l.rot as f32)
                    / factors.map_or(1., |v| v[j]);
                let (s, c) = l
                    .yarn
                    .map_or_else(|| theta.sin_cos(), |y| y.rotation(j, theta));
                (head[a], head[b]) = (head[a] * c - head[b] * s, head[a] * s + head[b] * c);
            }
            // mirrors: src/models/hunyuan-moe.cpp and hunyuan-vl.cpp and src/models/maincoder.cpp
            if matches!(
                self.arch,
                Arch::MAINCODER | Arch::HUNYUAN_VL | Arch::HUNYUAN_DENSE | Arch::HUNYUAN_MOE
            ) {
                rms(head, self.eps, self.w.expect(name, &[width])?)
            }
        }
        Ok(())
    }
    fn attention(
        &self,
        layer: (&Layer, bool),
        x: &[f32],
        (cache, wrapped): (&[Entry], &[Entry]),
        timeline: (&[usize], usize, Option<usize>),
        shared: Option<&Entry>,
        flash: bool,
    ) -> Result<(Vec<f32>, Entry)> {
        let (l, vision) = layer;
        let attn = if vision { "vis_attn" } else { "attn" };
        let p = &l.prefix;
        // mirrors: src/models/deci.cpp
        if l.taps != 0 {
            return lfm::step(&self.w, p, x, (cache, wrapped), l.taps);
        }
        if self.arch == Arch::DECI && l.kv == 0 {
            return Ok((
                self.w.linear(&format!("{p}.attn_output"), x, None)?,
                Entry {
                    k: vec![],
                    v: vec![],
                },
            ));
        }
        if let Some(ssm) = l.ssm.as_ref().filter(|_| self.arch != Arch::FALCON_H1) {
            return ssm.step(self, p, x, cache);
        }
        if let Some(delta) = &l.delta {
            return delta.step(self, p, x, cache);
        }
        let proj = |s: &str| self.w.linear(&format!("{p}.{attn}_{s}"), x, None);
        let nq = l.heads * l.width;
        let nk = l.kv * l.width;
        let nv = l.kv * l.value_width;
        let gated = matches!(
            self.arch,
            Arch::QWEN35 | Arch::CLOVER_MOE | Arch::QWEN35MOE | Arch::QWEN3NEXT
        );
        let qdim = nq
            .checked_mul(if gated { 2 } else { 1 })
            .ok_or_else(|| bad(p))?;
        let (mut q, mut k, mut v) = if shared.is_some() {
            (proj("q")?, vec![], vec![])
        } else if self.w.has(&format!("{p}.{attn}_qkv.weight")) {
            let mut all = proj("qkv")?;
            if all.len().checked_sub(qdim).and_then(|n| n.checked_sub(nk)) != Some(nv) {
                return Err(bad("QKV"));
            }
            let v = all.split_off(qdim + nk);
            let k = all.split_off(qdim);
            (all, k, v)
        } else {
            let k = proj("k")?;
            let v = if self.arch == Arch::GEMMA4 && !self.w.has(&format!("{p}.attn_v.weight")) {
                k.clone()
            } else {
                proj("v")?
            };
            (proj("q")?, k, v)
        };
        if let Some(slot) = timeline.2 {
            for (name, y) in [("q", &mut q), ("k", &mut k), ("v", &mut v)] {
                self.w.adapt(&format!("{p}.attn_{name}"), x, slot, y)?;
            }
        }
        if self.clamp > 0. {
            for t in q.iter_mut().chain(&mut k).chain(&mut v) {
                *t = t.clamp(-self.clamp, self.clamp)
            }
        }
        // mirrors: src/models/stablelm.cpp, optional per-head LayerNorm
        if matches!(
            self.arch,
            Arch::CHAMELEON | Arch::STABLELM | Arch::COMMAND_R
        ) {
            for (name, v, count) in [("q", &mut q, l.heads), ("k", &mut k, l.kv)] {
                let key = format!("{p}.attn_{name}_norm.weight");
                if self.w.has(&key) {
                    let w = self.w.expect(&key, &[l.width, count])?;
                    for (head, scale) in v.chunks_exact_mut(l.width).zip(w.chunks_exact(l.width)) {
                        let mean = head.iter().sum::<f32>() / l.width as f32;
                        for a in &mut *head {
                            *a -= mean
                        }
                        rms(
                            head,
                            if self.arch == Arch::CHAMELEON {
                                0.
                            } else {
                                self.eps
                            },
                            scale,
                        );
                    }
                    if self.arch == Arch::CHAMELEON {
                        let bias = format!("{p}.attn_{name}_norm.bias");
                        if self.w.has(&bias) {
                            add(v, self.w.expect(&bias, &[l.width, count])?)?;
                        }
                    }
                }
            }
        }
        if self.arch == Arch::MPT && self.w.has(&format!("{p}.attn_q_norm.weight")) {
            q = self.norm(&format!("{p}.attn_q_norm"), q)?;
            k = self.norm(&format!("{p}.attn_k_norm"), k)?;
        }
        // mirrors: src/models/olmo2.cpp (normalize across projected channels)
        // mirrors: src/models/minimax-m2.cpp, normalize before splitting heads
        if matches!(self.arch, Arch::MINIMAX_M2 | Arch::OLMO2 | Arch::OLMOE) {
            q = self.norm(&format!("{p}.attn_q_norm"), q)?;
            k = self.norm(&format!("{p}.attn_k_norm"), k)?;
        }
        let mut gate = vec![];
        if gated {
            if q.len() != qdim {
                return Err(bad(p));
            }
            let mut split = Vec::with_capacity(nq);
            for h in q.chunks_exact(2 * l.width) {
                split.extend_from_slice(&h[..l.width]);
                gate.extend_from_slice(&h[l.width..]);
            }
            q = split;
        }
        if q.len() != nq || shared.is_none() && (k.len() != nk || v.len() != nv) {
            return Err(bad("QKV widths"));
        }
        if self.arch == Arch::GEMMA4 {
            for head in v.chunks_exact_mut(l.width) {
                let r = (dot(head, head) / l.width as f32 + self.eps).sqrt().recip();
                for a in head {
                    *a *= r
                }
            }
        }
        let (positions, pos, slot) = timeline;
        if l.rope
            || matches!(
                self.arch,
                Arch::DOMYN_EDGE
                    | Arch::EXAONE_MOE
                    | Arch::MAPLE
                    | Arch::ERGO
                    | Arch::MAION_CODER
                    | Arch::BIENENELFE1
                    | Arch::KOLIBRI1
                    | Arch::FLINT
                    | Arch::AFMOE
            )
        {
            if self.arch == Arch::DOMYN_EDGE {
                for head in q.chunks_exact_mut(l.width) {
                    unit_rms(head, self.eps, 1.);
                }
                let gain = self
                    .w
                    .expect(&format!("{p}.attn_k_norm.weight"), &[l.width])?;
                for head in k.chunks_exact_mut(l.width) {
                    rms(head, self.eps, gain);
                }
            }
            self.rotate(&mut q, &format!("{p}.attn_q_norm.weight"), pos, l)?;
            self.rotate(&mut k, &format!("{p}.attn_k_norm.weight"), pos, l)?;
            if self.arch == Arch::TALKIE {
                let scales = self
                    .w
                    .expect(&format!("{p}.attn_q_norm.weight"), &[1, l.heads])?;
                for (head, scale) in q.chunks_exact_mut(l.width).zip(scales) {
                    unit_rms(head, self.eps, *scale);
                }
                for head in k.chunks_exact_mut(l.width) {
                    unit_rms(head, self.eps, 1.);
                }
            }
            if self.kq_norm {
                for h in q
                    .chunks_exact_mut(l.width)
                    .chain(k.chunks_exact_mut(l.width))
                {
                    let scale = (dot(h, h) / l.width as f32 + self.eps).sqrt().recip();
                    for v in h {
                        *v *= scale
                    }
                }
            }
        } else if self.arch == Arch::LLAMA4 {
            let scale = 1. + 0.1 * (1. + ((pos + 1) / LLAMA4_CHUNK) as f32).ln();
            for v in &mut q {
                *v *= scale
            }
        }
        if self.temperature > 0. {
            let temp = 1. + self.temperature * (1. + (pos / self.floor) as f32).ln();
            for v in &mut q {
                *v *= temp
            }
        }
        let cache = if l.window > 0 && !self.bounded {
            &cache[positions.partition_point(|&v| v < (pos + 1).saturating_sub(l.window))..]
        } else {
            cache
        };
        let masks = if let Some(index) = l.msa.as_ref().filter(|_| flash) {
            Some(index.select(self, l, x, (cache, positions), pos, &mut k)?)
        } else {
            None
        };
        let entry = Entry { k, v };
        let sinks = if matches!(
            self.arch,
            Arch::FLINT | Arch::OPENAI_MOE | Arch::GRANITE_SWA
        ) || self.arch == Arch::MIMO2
            && self.w.has(&format!("{p}.attn_sinks.weight"))
        {
            Some(
                self.w
                    .expect(&format!("{p}.attn_sinks.weight"), &[l.heads])?,
            )
        } else {
            None
        };
        let scale = if self.arch == Arch::DOMYN_EDGE {
            (l.width as f32).sqrt().recip()
        } else {
            self.scale
        };
        let mut out = vec![0.; l.heads * l.value_width];
        for (h, (query, y)) in q
            .chunks_exact(l.width)
            .zip(out.chunks_exact_mut(l.value_width))
            .enumerate()
        {
            let a = h / (l.heads / l.kv) * l.width;
            let range = a..a + l.width;
            let value_start = h / (l.heads / l.kv) * l.value_width;
            // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_soft_max_f32
            let slope = if self.alibi > 0. {
                let pow = 1usize << l.heads.ilog2();
                let exponent = if h < pow {
                    (h + 1) as f32
                } else {
                    (h - pow) as f32 + 0.5
                };
                (-self.alibi * exponent / pow as f32).exp2()
            } else {
                0.
            };
            let rows = cache
                .iter()
                .chain(wrapped)
                .chain(std::iter::once(shared.unwrap_or(&entry)))
                .enumerate()
                .filter(|(index, _)| {
                    masks
                        .as_ref()
                        .is_none_or(|m| m[h / (l.heads / l.kv)][*index])
                })
                .map(|(index, e)| {
                    let distance = pos
                        - positions
                            .get(positions.len() - cache.len() - wrapped.len() + index)
                            .copied()
                            .unwrap_or(pos);
                    (
                        cap(dot(query, &e.k[range.clone()]) * scale, self.attn_cap)
                            - slope * distance as f32,
                        &e.v[value_start..value_start + l.value_width],
                    )
                });
            // Attention sinks contribute probability mass with zero value.
            let sink = sinks.map_or(f32::NEG_INFINITY, |v| v[h]);
            let mut max = if flash {
                sink
            } else {
                rows.clone().map(|r| r.0).fold(sink, f32::max)
            };
            let mut z = if sinks.is_some() {
                (sink - max).exp()
            } else {
                0.
            };
            for (score, value) in rows {
                if score > max {
                    let r = (max - score).exp();
                    for b in &mut *y {
                        *b *= r
                    }
                    z *= r;
                    max = score
                }
                let weight = (score - max).exp();
                z += weight;
                for (b, t) in y.iter_mut().zip(value) {
                    *b += weight * t
                }
            }
            for b in y {
                *b /= z
            }
        }
        if self.arch == Arch::SPARK2_5
            || self.arch == Arch::LFM3
            || self.arch == Arch::STEP35 && self.w.has(&format!("{p}.attn_gate.weight"))
        {
            let gates = self.w.linear(&format!("{p}.attn_gate"), x, None)?;
            for (head, g) in out.chunks_exact_mut(l.width).zip(gates) {
                let gain = 1. / (1. + (-g).exp());
                for v in head {
                    *v *= gain;
                }
            }
        }
        if self.arch == Arch::LAGUNA {
            let gates = self.w.linear(&format!("{p}.attn_gate"), x, None)?;
            let stride = if gates.len() == l.heads { l.width } else { 1 };
            for (row, b) in out.chunks_exact_mut(stride).zip(gates) {
                let gain = b.max(0.) + (-b.abs()).exp().ln_1p();
                for v in row {
                    *v *= gain;
                }
            }
        }
        if matches!(self.arch, Arch::AFMOE | Arch::MINICPM5_MOE) {
            gate = self.w.linear(&format!("{p}.attn_gate"), x, None)?;
        }
        for (v, b) in out.iter_mut().zip(gate) {
            *v /= 1. + (-b).exp()
        }
        Ok((
            {
                // mirrors: src/models/bitnet.cpp, normalize before projecting
                if self.arch == Arch::BITNET {
                    out = self.norm(&format!("{p}.attn_sub_norm"), out)?;
                }
                let name = format!("{p}.{attn}_output");
                let mut y = self.w.linear(&name, &out, None)?;
                if let Some(slot) = slot {
                    self.w.adapt(&name, &out, slot, &mut y)?;
                }
                if l.value_scale != 1. {
                    for v in &mut y {
                        *v *= l.value_scale;
                    }
                }
                y
            },
            entry,
        ))
    }
    // mirrors: src/llama-graph.cpp::build_moe_ffn
    fn ff(&self, l: &Layer, x: &[f32], residual: &[f32], slot: Option<usize>) -> Result<Vec<f32>> {
        self.ff_branch(l, x, residual, slot, false)
    }
    fn ff_branch(
        &self,
        l: &Layer,
        x: &[f32],
        residual: &[f32],
        slot: Option<usize>,
        vision: bool,
    ) -> Result<Vec<f32>> {
        let mlp = if vision { "vis" } else { "ffn" };
        let p = &l.prefix;
        let run = |id: Option<usize>, x: &[f32], suffix: &str| {
            let linear = |s: &str, v: &[f32]| -> Result<Vec<f32>> {
                let name = format!("{p}.{mlp}_{s}{suffix}");
                let mut y = self.w.linear(&name, v, id)?;
                if self.arch == Arch::OPENAI_MOE {
                    let expert = id.ok_or_else(|| bad("OpenAI expert index"))?;
                    let bias = self.w.row(&format!("{name}.bias"), expert)?;
                    add(&mut y, &bias)?;
                }
                if let Some(slot) = slot {
                    self.w.adapt(&name, v, slot, &mut y)?;
                }
                Ok(y)
            };
            let fused = matches!(self.arch, Arch::COHERE2MOE | Arch::CLOVER_MOE)
                && id.is_some()
                && self.w.has(&format!("{p}.ffn_gate_up_exps.weight"));
            let mut up = linear(if fused { "gate_up" } else { "up" }, x)?;
            // mirrors: ggml/src/ggml-cpu/unary-ops.cpp::op_xielu
            if let Some([an, ap, beta, eps]) = l.xielu {
                for v in &mut up {
                    let a = *v;
                    *v = if a > 0. {
                        ap * a * a + beta * a
                    } else {
                        (a.min(eps).exp_m1() - a) * an + beta * a
                    };
                }
                return linear("down", &up);
            }
            // mirrors: src/models/arcee.cpp, jais2.cpp and nemotron.cpp
            if matches!(
                self.arch,
                Arch::ERGO
                    | Arch::PLM
                    | Arch::ARCEE
                    | Arch::JAIS2
                    | Arch::NEMOTRON
                    | Arch::NEMOTRON_H
                    | Arch::NEMOTRON_H_MOE
            ) {
                for v in &mut up {
                    let r = v.max(0.);
                    *v = r * r;
                }
                return linear("down", &up);
            }
            if matches!(
                self.arch,
                Arch::PHI2
                    | Arch::CODESHELL
                    | Arch::GPT2
                    | Arch::GPTNEOX
                    | Arch::FALCON
                    | Arch::MPT
                    | Arch::STARCODER
                    | Arch::STARCODER2
                    | Arch::BLOOM
            ) {
                for b in &mut up {
                    *b *= 0.5 * (1. + (0.7978846 * *b * (1. + 0.044715 * *b * *b)).tanh())
                }
                if let Some(scales) = self.w.optional(&format!("{p}.ffn_act.scales"), up.len())? {
                    for (x, s) in up.iter_mut().zip(scales) {
                        *x /= s
                    }
                }
                return linear("down", &up);
            }
            // mirrors: src/models/phi3.cpp::graph, fused SwiGLU
            // mirrors: src/models/chatglm.cpp and glm4.cpp
            let gate = if fused
                || matches!(
                    self.arch,
                    Arch::PLAMO3 | Arch::PHI3 | Arch::CHATGLM | Arch::GLM4
                )
                || (self.arch == Arch::GRANITE_SWA && suffix == "_shexp")
            {
                if up.len() % 2 != 0 {
                    return Err(bad("SwiGLU width"));
                }
                let right = up.split_off(up.len() / 2);
                std::mem::replace(&mut up, right)
            } else {
                linear("gate", x)?
            };
            if gate.len() != up.len() {
                return Err(bad("gate"));
            }
            // mirrors: src/llama-graph.cpp::build_moe_ffn and build_ffn
            let limit = l.swiglu_limits[usize::from(id.is_some())];
            for (a, b) in up.iter_mut().zip(gate) {
                // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_swiglu_oai_f32
                if matches!(self.arch, Arch::OPENAI_MOE | Arch::MINIMAX_M3) {
                    let x = b.min(7.);
                    *a = (x / (1. + (-1.702 * x).exp())) * (a.clamp(-7., 7.) + 1.);
                    continue;
                }
                if limit > 1e-6 {
                    // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_swiglu_clamp_f32
                    if self.arch == Arch::MAPLE {
                        let gate = b.min(limit);
                        *a = a.clamp(-limit, limit) * gate / (1. + (-gate).exp());
                        continue;
                    }
                    *a = a.clamp(-limit, limit) * (b / (1. + (-b).exp())).min(limit);
                    continue;
                }
                *a *= if self.arch == Arch::SPARK2_5 {
                    encoder::gelu_erf(b)
                } else if self.arch == Arch::SMALLTHINKER {
                    b.max(0.)
                } else if self.gemma || self.arch == Arch::GROK {
                    0.5 * b * (1. + (0.7978846 * b * (1. + 0.044715 * b * b)).tanh())
                } else {
                    b / (1. + (-b).exp())
                }
            }
            if self.arch == Arch::BITNET {
                up = self.norm(&format!("{p}.ffn_sub_norm"), up)?;
            }
            linear("down", &up)
        };
        if !l.routed {
            return run(None, x, "");
        }
        let four = self.arch == Arch::GEMMA4;
        let mut router = residual.to_vec();
        let mut dense = vec![];
        let expert;
        // mirrors: src/models/arctic.cpp, separate dense and expert inputs
        let latent = self.arch == Arch::MAION_CODER
            || self.arch == Arch::NEMOTRON_H_MOE
                && self.w.has(&format!("{p}.ffn_latent_down.weight"));
        let (input, x) = if latent {
            expert = self.w.linear(&format!("{p}.ffn_latent_down"), x, None)?;
            (x, expert.as_slice())
        } else if self.arch == Arch::ARCTIC {
            dense = run(None, x, "")?;
            expert = self.norm(&format!("{p}.ffn_norm_exps"), residual.to_vec())?;
            (expert.as_slice(), expert.as_slice())
        } else if four {
            dense = self.norm(&format!("{p}.post_ffw_norm_1"), run(None, x, "")?)?;
            expert = self.norm(&format!("{p}.pre_ffw_norm_2"), residual.to_vec())?;
            rms(
                &mut router,
                self.eps,
                self.w
                    .expect(&format!("{p}.ffn_gate_inp.scale"), &[x.len()])?,
            );
            for v in &mut router {
                *v /= (x.len() as f32).sqrt()
            }
            (router.as_slice(), expert.as_slice())
        } else {
            (x, x)
        };
        let scores = self.w.linear(&format!("{p}.ffn_gate_inp"), input, None)?;
        let mut ids: Vec<_> = (0..scores.len()).collect();
        let selected_softmax = self.arch == Arch::OPENAI_MOE;
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sigmoid = self.router_sigmoid || self.mla.as_ref().is_some_and(|m| m.sigmoid);
        let mut probs: Vec<_> = scores
            .iter()
            .map(|&s| {
                if sigmoid {
                    1. / (1. + (-s).exp())
                } else {
                    (s - peak).exp()
                }
            })
            .collect();
        if !sigmoid && !selected_softmax {
            let sum: f32 = probs.iter().sum();
            for v in &mut probs {
                *v /= sum
            }
        }
        let bias = self
            .w
            .optional(&format!("{p}.exp_probs_b.bias"), scores.len())?;
        let rank = |i: usize| {
            // Selection uses biased logits. Mixture weights use the original scores.
            if bienenelfe(self.arch) {
                scores[i] + bias.map_or(0., |b| b[i])
            } else if selected_softmax || self.arch == Arch::LLAMA4 {
                scores[i]
            } else {
                probs[i] + bias.map_or(0., |b| b[i])
            }
        };
        ids.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
        ids.truncate(l.experts_used);
        let mut out = vec![0.; x.len()];
        let weight = |i: usize| probs[i];
        // mirrors: src/models/rnd1.cpp normalizes the selected softmax weights.
        let z: f32 = if !matches!(
            self.arch,
            Arch::QWEN2MOE | Arch::LLADA_MOE | Arch::JAMBA | Arch::OLMOE | Arch::DEEPSEEK
        ) && self.router_normalize
            && self.mla.as_ref().is_none_or(|m| m.normalize)
        {
            ids.iter()
                .copied()
                .map(weight)
                .sum::<f32>()
                .max(6.1035156e-5)
        } else {
            1.
        };
        let z = z / self
            .mla
            .as_ref()
            .map_or(self.expert_scale, |m| m.multiplier);
        for &i in &ids {
            if self.arch == Arch::LLAMA4 {
                let factor = 1. / (1. + (-scores[i]).exp());
                let input: Vec<_> = x.iter().map(|a| factor * a).collect();
                add(&mut out, &run(Some(i), &input, "_exps")?)?;
                continue;
            }
            let mut y = run(Some(i), x, "_exps")?;
            // mirrors: src/llama-graph.cpp::build_moe_ffn, normalize before mixing.
            if self.arch == Arch::ERGO {
                rms(
                    &mut y,
                    self.eps,
                    &self.w.row(&format!("{p}.ffn_post_exp_norm.weight"), i)?,
                );
            }
            for a in &mut y {
                *a *= weight(i) / z
            }
            add(&mut out, &y)?
        }
        if latent {
            out = self.w.linear(&format!("{p}.ffn_latent_up"), &out, None)?;
        }
        if self.arch == Arch::NEMOTRON_H_MOE {
            add(&mut out, &run(None, input, "_shexp")?)?;
        }
        if self.arch == Arch::ARCTIC {
            add(&mut out, &dense)?;
        }
        if self.arch == Arch::ERGO {
            let shared = self.norm(&format!("{p}.ffn_post_shexp_norm"), run(None, x, "_shexp")?)?;
            add(&mut out, &shared)?;
            return Ok(out);
        }
        // mirrors: src/models/deepseek.cpp
        if self.router_shared
            || self.arch == Arch::DEEPSEEK
            || self.mla.as_ref().is_some_and(|m| m.shared > 0)
        {
            add(&mut out, &run(None, x, "_shexp")?)?;
            if self.arch == Arch::COHERE2MOE {
                for y in &mut out {
                    *y *= 0.5;
                }
            }
        }
        if four {
            out = self.norm(&format!("{p}.post_ffw_norm_2"), out)?;
            add(&mut out, &dense)?;
        }
        // mirrors: src/models/granite-moe.cpp and granite-hybrid.cpp
        if self.arch == Arch::LLAMA4
            || (matches!(
                self.arch,
                Arch::GRANITE_MOE | Arch::GRANITE_HYBRID | Arch::GRANITE_SWA | Arch::ERNIE4_5_MOE
            ) && self.w.has(&format!("{p}.ffn_up_shexp.weight")))
        {
            add(&mut out, &run(None, x, "_shexp")?)?;
        } else if self.arch == Arch::GROK && self.w.has(&format!("{p}.ffn_up.weight")) {
            add(&mut out, &run(None, x, "")?)?;
            for v in &mut out {
                *v *= std::f32::consts::FRAC_1_SQRT_2
            }
        } else if matches!(
            self.arch,
            Arch::QWEN3NEXT | Arch::QWEN35MOE | Arch::QWEN2MOE
        ) || self.arch == Arch::CLOVER_MOE
            && self.w.has(&format!("{p}.ffn_up_shexp.weight"))
        {
            // mirrors: src/models/qwen35moe.cpp and src/models/qwen2moe.cpp
            // mirrors: src/models/qwen3next.cpp::build_layer_ffn
            let gate = self
                .w
                .expect(&format!("{p}.ffn_gate_inp_shexp.weight"), &[x.len()])?;
            let scale = 1. / (1. + (-dot(gate, x)).exp());
            let mut shared = run(None, x, "_shexp")?;
            for v in &mut shared {
                *v *= scale
            }
            add(&mut out, &shared)?;
        }
        Ok(out)
    }
}
impl Session<'_> {
    /// Logical sequence length, including positions evicted from sliding attention.
    pub fn len(&self) -> usize {
        self.positions.len()
    }
    /// Whether the sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Number of resident history rows in the first layer.
    pub fn cached_rows(&self) -> usize {
        self.cache[0].len()
    }

    /// Total stored history rows across all cache buffers, counting shared KV once.
    pub fn total_cached_rows(&self) -> usize {
        self.cache.iter().map(|rows| rows.len()).sum()
    }

    /// Zero-based layer supplying history, including Gemma 4 shared KV.
    pub fn cache_owner(&self, layer: usize) -> Option<usize> {
        self.g.layers.get(layer).map(|l| l.source.unwrap_or(layer))
    }

    /// Resident rows visible to this layer. Shared layers report their owner's rows.
    pub fn cached_rows_for_layer(&self, layer: usize) -> Option<usize> {
        self.cache_owner(layer).map(|owner| self.cache[owner].len())
    }

    /// Discard tokens following a prefix. Evicted rows are replayed on the next append.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len() {
            return;
        }
        let rebuild = !self.g.recurrent_limits.is_empty()
            || self.g.bounded
                && self
                    .g
                    .layers
                    .iter()
                    .zip(&self.cache)
                    .any(|(l, rows)| l.source.is_none() && rows.len() < self.len());
        self.replay_inputs.truncate(n);
        self.positions.truncate(n);
        self.routes.truncate(n);
        for layer in &mut self.cache {
            layer.truncate(if rebuild { 0 } else { n })
        }
    }
    /// Append a nonempty prompt, rolling back on failure.
    pub fn extend(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        let n = self.len();
        let mut result = Err(Error::new(ErrorKind::InvalidInput, "empty prompt"));
        for &id in ids {
            result = self.decode(id);
            if result.is_err() {
                self.truncate(n);
                break;
            }
        }
        result
    }
    /// Append a token and return next-token logits.
    pub fn decode(&mut self, id: usize) -> Result<Vec<f32>> {
        let pos = self.positions.last().map_or(0, |p| p + 1);
        self.decode_at(id, pos)
    }
    /// Append a token at an explicit zero-based position. Positions may repeat
    /// or skip ahead but must stay below the context limit and never decrease.
    pub fn decode_at(&mut self, id: usize, pos: usize) -> Result<Vec<f32>> {
        Ok(self.step(Some(id), &[], pos)?.0)
    }
    pub(crate) fn step(
        &mut self,
        token: Option<usize>,
        embedding: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.g.decision_eps.is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "use Model::decision_scores",
            ));
        }
        if (self.g.bounded || !self.g.recurrent_limits.is_empty())
            && !self.is_empty()
            && self.cached_rows() == 0
        {
            // Rebuild separately so a failed replay leaves the prefix intact.
            let mut rebuilt = self.g.session(self.flash);
            for (input, &position) in self.replay_inputs.iter().zip(&self.positions) {
                match input {
                    crate::Input::Token(id) => rebuilt.forward(Some(*id), &[], position)?,
                    crate::Input::Embedding(row) => rebuilt.forward(None, row, position)?,
                };
            }
            *self = rebuilt;
        }
        self.forward(token, embedding, pos)
    }
    fn forward(
        &mut self,
        token: Option<usize>,
        embedding: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = self.g;
        if g.is_encoder() {
            return Err(bad("use Context::encode"));
        }
        if self.len() >= g.context
            || pos >= g.context
            || self.positions.last().is_some_and(|p| *p > pos)
        {
            return Err(Error::new(ErrorKind::InvalidInput, "context full"));
        }
        let route = if let Some(router) = &g.router {
            Some(router.route(
                token.ok_or_else(|| bad("switch requires token IDs"))?,
                &self.routes,
            ))
        } else {
            None
        };
        let slot = route.map(|v| v.1);
        let mut x = if let Some(id) = route.map(|v| v.0).or(token) {
            g.w.row("token_embd.weight", id)?
        } else {
            let width = g.w.get("token_embd.weight")?.dims[0];
            if width.checked_mul(g.deepstack + 1) != Some(embedding.len())
                || g.per != 0
                || !embedding.iter().all(|v| v.is_finite())
            {
                return Err(bad("input embedding"));
            }
            embedding[..width].to_vec()
        };
        if g.embedding_scale != 1. && token.is_some() {
            for v in &mut x {
                *v *= g.embedding_scale
            }
        }
        if g.arch == Arch::AFMOE || g.gemma && token.is_some() {
            let scale = (x.len() as f32).sqrt();
            for v in &mut x {
                *v *= scale
            }
        }
        if matches!(g.arch, Arch::GPT2 | Arch::STARCODER) {
            add(&mut x, &g.w.row("position_embd.weight", pos)?)?
        }
        let per = g.per_layer(token.unwrap_or_default(), &x)?;
        if matches!(g.arch, Arch::RWKV6 | Arch::RWKV7 | Arch::BLOOM) {
            x = g.norm("token_embd_norm", x)?;
        }
        let talkie_skip = if g.arch == Arch::TALKIE {
            unit_rms(&mut x, g.eps, 1.);
            Some(x.clone())
        } else {
            None
        };
        let mut first = vec![];
        let mut pending = Vec::new();
        let mut recurrent_rows = vec![];
        let mut selected = Vec::new();
        // mirrors: src/models/cogvlm.cpp selects visual experts for projected embeddings.
        // A local layer holds a suffix of the logical positions. Equal
        // positions must stay together, even across a ring wrap.
        let expired = |i: usize, resident: usize| {
            if !g.bounded {
                return 0;
            }
            let layer = &g.layers[i];
            if layer.chunk {
                // All resident rows belong to the previous token's block.
                let start = pos / LLAMA4_CHUNK * LLAMA4_CHUNK;
                return if self.positions.last().is_some_and(|&last| last < start) {
                    resident
                } else {
                    0
                };
            }
            if layer.taps != 0 || layer.window == 0 {
                return 0;
            }
            let floor = (pos + 1).saturating_sub(layer.window);
            self.positions[self.positions.len() - resident..].partition_point(|p| *p < floor)
        };
        let vision = g.arch == Arch::COGVLM && token.is_none();
        for (i, l) in g.layers.iter().enumerate() {
            let owner = l.source.unwrap_or(i);
            let history = &mut self.cache[owner];
            let (cache, wrapped): (&[Entry], &[Entry]) = if g.bounded {
                let evict = expired(owner, history.len());
                let (a, b) = history.as_slices();
                (
                    &a[evict.min(a.len())..],
                    &b[evict.saturating_sub(a.len())..],
                )
            } else {
                (history.make_contiguous(), &[])
            };
            let p = &l.prefix;
            if g.wkv != 0 {
                pending.push(g.rwkv_block(l, &mut x, cache.last(), &mut first)?);
                if g.rescale != 0 && (i + 1) % g.rescale == 0 {
                    for v in &mut x {
                        *v *= 0.5
                    }
                }
                continue;
            }
            if l.heads == 0 {
                pending.push(Entry {
                    k: vec![],
                    v: vec![],
                });
                if !l.skip_ff {
                    let name = if matches!(g.arch, Arch::NEMOTRON_H | Arch::NEMOTRON_H_MOE) {
                        "attn_norm"
                    } else {
                        "ffn_norm"
                    };
                    let b = g.norm(&format!("{p}.{name}"), x.clone())?;
                    let y = g.ff(l, &b, &x, slot)?;
                    add(&mut x, &y)?;
                }
                continue;
            }
            // mirrors: src/models/falcon.cpp, gptneox.cpp and mpt.cpp
            let parallel = if g.parallel {
                Some(g.norm(&format!("{p}.ffn_norm"), x.clone())?)
            } else {
                None
            };
            let arctic = (g.arch == Arch::ARCTIC).then(|| x.clone());
            let a = if g.swin || matches!(g.arch, Arch::EXAONE4 | Arch::OLMO2) {
                x.clone()
            } else {
                g.norm(&format!("{p}.attn_norm"), x.clone())?
            };
            let query = if g.arch == Arch::FALCON && g.w.has(&format!("{p}.attn_norm_2.weight")) {
                Some(g.norm(&format!("{p}.attn_norm_2"), x.clone())?)
            } else {
                None
            };
            let (y, entry) = if let Some(kda) = &l.kda {
                kda.step(g, l, &a, cache)?
            } else if let Some(mla) = &g.mla {
                mla.step(g, l, &a, cache, pos, &mut selected)?
            } else {
                g.attention(
                    (l, vision),
                    query.as_deref().unwrap_or(&a),
                    (cache, wrapped),
                    (&self.positions, pos, slot),
                    l.source.map(|j| &pending[j]),
                    self.flash,
                )?
            };
            let mut y = if g.swin {
                g.norm(&format!("{p}.attn_norm"), y)?
            } else if g.arch == Arch::GROK {
                g.norm(&format!("{p}.attn_output_norm"), y)?
            } else if g.post
                || g.arch == Arch::AFMOE
                || l.lfm_post
                || matches!(g.arch, Arch::EXAONE4 | Arch::OLMO2 | Arch::GLM4)
            {
                g.norm(&format!("{p}.post_attention_norm"), y)?
            } else {
                y
            };
            // mirrors: src/models/falcon-h1.cpp. Commit both histories together.
            if g.arch == Arch::FALCON_H1 {
                let ssm = l.ssm.as_ref().ok_or_else(|| bad("Falcon-H1 SSM"))?;
                let (state_out, row) =
                    ssm.step(g, p, &a, self.cache[g.layers.len() + i].make_contiguous())?;
                add(&mut y, &state_out)?;
                recurrent_rows.push(row);
            }
            if g.residual != 1. {
                for v in &mut y {
                    *v *= g.residual
                }
            }
            pending.push(entry);
            if l.skip_ff {
                continue;
            }
            if g.arch == Arch::ERGO {
                let dim = x.len();
                for (v, s) in x
                    .iter_mut()
                    .zip(g.w.expect(&format!("{p}.attn_resid_scale.weight"), &[dim])?)
                {
                    *v *= s;
                }
            }
            add(&mut x, &y)?;
            if matches!(
                g.arch,
                Arch::MAMBA | Arch::MAMBA2 | Arch::NEMOTRON_H | Arch::NEMOTRON_H_MOE
            ) {
                continue;
            }
            let norm = if g.arch == Arch::DBRX {
                "attn_output_norm"
            } else if matches!(
                g.arch,
                Arch::QWEN35
                    | Arch::CLOVER_MOE
                    | Arch::QWEN35MOE
                    | Arch::QWEN3NEXT
                    | Arch::SEED_OSS
                    | Arch::OPENAI_MOE
                    | Arch::GLM4_MOE
            ) {
                "post_attention_norm"
            } else {
                "ffn_norm"
            };
            let mut b = if g.swin {
                y
            } else if matches!(g.arch, Arch::EXAONE4 | Arch::OLMO2) {
                x.clone()
            } else if let Some(v) = parallel {
                v
            } else if matches!(
                g.arch,
                Arch::PHI2
                    | Arch::FALCON
                    | Arch::PLAMO
                    | Arch::COMMAND_R
                    | Arch::COHERE2
                    | Arch::COHERE2MOE
            ) || g.arch == Arch::STABLELM && !g.w.has(&format!("{p}.ffn_norm.weight"))
            {
                a
            } else {
                g.norm(&format!("{p}.{norm}"), x.clone())?
            };
            for (v, a) in b.iter_mut().zip(&l.ada) {
                *v *= 1. + a
            }
            let ff = g.ff_branch(l, &b, arctic.as_deref().unwrap_or(&x), slot, vision)?;
            let mut ff = if g.swin {
                g.norm(&format!("{p}.ffn_norm"), ff)?
            } else if g.arch == Arch::GROK && g.w.has(&format!("{p}.layer_output_norm.weight")) {
                g.norm(&format!("{p}.layer_output_norm"), ff)?
            } else if g.post
                || g.arch == Arch::AFMOE
                || l.lfm_post
                || matches!(
                    g.arch,
                    Arch::EXAONE4 | Arch::GROK | Arch::OLMO2 | Arch::GLM4
                )
            {
                g.norm(&format!("{p}.post_ffw_norm"), ff)?
            } else {
                ff
            };
            if g.residual != 1. {
                for a in &mut ff {
                    *a *= g.residual
                }
            }
            if g.arch == Arch::ERGO {
                let dim = x.len();
                for (v, s) in x
                    .iter_mut()
                    .zip(g.w.expect(&format!("{p}.ffn_resid_scale.weight"), &[dim])?)
                {
                    *v *= s;
                }
            }
            add(&mut x, &ff)?;
            if let Some(skip) = &talkie_skip {
                let gain =
                    g.w.expect(&format!("{p}.layer_output_scale.weight"), &[1])?[0];
                for (v, e) in x.iter_mut().zip(skip) {
                    *v += gain * e;
                }
            }
            if l.normalize_after {
                x = g.norm("output_norm", x)?;
            }
            // mirrors: src/models/qwen3vl.cpp and src/models/qwen3vlmoe.cpp
            if token.is_none() && i < g.deepstack {
                let width = x.len();
                add(&mut x, &embedding[(i + 1) * width..(i + 2) * width])?;
            }
            if g.arch == Arch::GEMMA4 {
                g.finish_layer(p, &mut x, &per[i * g.per..(i + 1) * g.per])?;
            }
        }
        let x = g.norm(
            if matches!(g.arch, Arch::LFM2 | Arch::LFM2MOE) {
                "token_embd_norm"
            } else {
                "output_norm"
            },
            x,
        )?;
        let mut out = if g.decision_eps.is_some() {
            Vec::new()
        } else {
            g.w.linear(
                if g.arch != Arch::PLM && g.w.has("output.weight") {
                    "output"
                } else {
                    "token_embd"
                },
                &x,
                None,
            )?
        };
        if g.logit_scale != 1. {
            for v in &mut out {
                *v *= g.logit_scale
            }
        }
        if g.final_cap > 0. {
            for y in &mut out {
                *y = cap(*y, g.final_cap)
            }
        }
        // mirrors: src/models/chameleon.cpp, suppress image IDs for text output
        if g.arch == Arch::CHAMELEON {
            let end = out.len().min(8196);
            if end > 4 {
                out[4..end].fill(f32::MIN);
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(bad("non-finite logits"));
        }
        // Preserve the finite check on actual model scores before masking.
        if g.arch == Arch::MOSHI {
            out.resize(g.w.get("token_embd.weight")?.dims[1], f32::NEG_INFINITY);
        }
        for (i, (c, e)) in self
            .cache
            .iter_mut()
            .zip(pending.into_iter().chain(recurrent_rows))
            .enumerate()
        {
            if let Some(&Some(limit)) = g.recurrent_limits.get(i) {
                if c.len() == limit {
                    c.pop_front();
                }
                // Only the newest row needs its matrix. Older rows still
                // supply raw convolution inputs through k.
                if let Some(previous) = c.back_mut() {
                    previous.v = Vec::new();
                }
                c.push_back(e);
                continue;
            }
            // Gemma 4 readers use the owner's pending row and its stored history.
            if g.layers.get(i).is_some_and(|l| l.source.is_some()) {
                continue;
            }
            // Evict only after all layers and the output projection succeed.
            // Short convolutions need taps - 1 previous inputs during the
            // forward pass. Retire the oldest only when committing this row.
            let evict = match g.layers.get(i) {
                Some(l) if l.taps != 0 => c.len().saturating_sub(l.taps - 2),
                _ => expired(i, c.len()),
            };
            if evict != 0 {
                c.drain(..evict);
            }
            c.push_back(e)
        }
        if g.bounded || !g.recurrent_limits.is_empty() {
            self.replay_inputs.push(match token {
                Some(id) => crate::Input::Token(id),
                None => crate::Input::Embedding(embedding.to_vec()),
            });
        }
        if let Some((_, _, state)) = route {
            self.routes.push(state);
        }
        self.positions.push(pos);
        Ok((out, x))
    }
}
