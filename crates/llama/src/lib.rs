//! GGUF inspection and incremental CPU inference.
#![deny(missing_docs)]
#![forbid(unsafe_code)]
mod context;
#[allow(deprecated)]
pub use context::{Batch, BatchExt, BatchRow, Context, ContextParams, Input, Pooling};
mod runtime;
use ggml::Type;
pub use runtime::{DiffusionSchedule, LoraFactor, Session, lora_target};
/// LLAMA_FTYPE_GUESSED flag from llama.h.
pub const GUESSED: u32 = 1024;
// mirrors: src/llama-model-loader.cpp::llama_ftype_name and src/llama-quant.cpp
const FORMATS: &[(u32, &str, Type)] = &[
    (0, "all F32", Type::F32),
    (1, "F16", Type::F16),
    (2, "Q4_0", Type::Q4_0),
    (3, "Q4_1", Type::Q4_1),
    (7, "Q8_0", Type::Q8_0),
    (8, "Q5_0", Type::Q5_0),
    (9, "Q5_1", Type::Q5_1),
    (10, "Q2_K - Medium", Type::Q2_K),
    (11, "Q3_K - Small", Type::Q3_K),
    (12, "Q3_K - Medium", Type::Q3_K),
    (13, "Q3_K - Large", Type::Q3_K),
    (14, "Q4_K - Small", Type::Q4_K),
    (15, "Q4_K - Medium", Type::Q4_K),
    (16, "Q5_K - Small", Type::Q5_K),
    (17, "Q5_K - Medium", Type::Q5_K),
    (18, "Q6_K", Type::Q6_K),
    (19, "IQ2_XXS - 2.0625 bpw", Type::IQ2_XXS),
    (20, "IQ2_XS - 2.3125 bpw", Type::IQ2_XS),
    (21, "Q2_K - Small", Type::Q2_K),
    (22, "IQ3_XS - 3.3 bpw", Type::IQ3_S),
    (23, "IQ3_XXS - 3.0625 bpw", Type::IQ3_XXS),
    (24, "IQ1_S - 1.5625 bpw", Type::IQ1_S),
    (25, "IQ4_NL - 4.5 bpw", Type::IQ4_NL),
    (26, "IQ3_S - 3.4375 bpw", Type::IQ3_S),
    (27, "IQ3_S mix - 3.66 bpw", Type::IQ3_S),
    (28, "IQ2_S - 2.5 bpw", Type::IQ2_S),
    (29, "IQ2_M - 2.7 bpw", Type::IQ2_S),
    (30, "IQ4_XS - 4.25 bpw", Type::IQ4_XS),
    (31, "IQ1_M - 1.75 bpw", Type::IQ1_M),
    (32, "BF16", Type::BF16),
    (36, "TQ1_0 - 1.69 bpw ternary", Type::TQ1_0),
    (37, "TQ2_0 - 2.06 bpw ternary", Type::TQ2_0),
    (38, "MXFP4 MoE", Type::MXFP4),
    (39, "NVFP4", Type::NVFP4),
    (40, "Q1_0", Type::Q1_0),
    (41, "Q2_0", Type::Q2_0),
    (42, "F8_E4M3", Type::F8_E4M3),
    (143, "PTQ1_0 - 1.75 bpw ternary", Type::PTQ1_0),
];
/// Return the loader display name for a llama_ftype, including the guessed flag.
/// ```
/// assert_eq!(vexa_llama_rs::ftype_name(21).as_deref(),Some("Q2_K - Small"));
/// ```
pub fn ftype_name(id: u32) -> Option<String> {
    let (_, name, _) = FORMATS.iter().find(|x| x.0 == id & !GUESSED)?;
    Some(if id & GUESSED == 0 {
        name.to_string()
    } else {
        format!("(guessed) {name}")
    })
}
/// Inverse of [ftype_name] for the non-removed llama.h formats.
pub fn parse_ftype(name: &str) -> Option<u32> {
    let (flag, base) = name
        .strip_prefix("(guessed) ")
        .map_or((0, name), |v| (GUESSED, v));
    FORMATS.iter().find(|x| x.1 == base).map(|x| x.0 | flag)
}
/// Default tensor storage for a llama_ftype. Mixed IQ2_M and IQ3_M models
/// use IQ2_S and IQ3_S as their respective base types.
pub fn default_type(id: u32) -> Option<Type> {
    FORMATS.iter().find(|x| x.0 == id & !GUESSED).map(|x| x.2)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn file_formats() {
        for &(id, name, ty) in FORMATS {
            for flag in [0, GUESSED] {
                assert_eq!(
                    parse_ftype(&ftype_name(id | flag).unwrap()),
                    Some(id | flag)
                );
                assert_eq!(default_type(id | flag), Some(ty));
            }
            if name.starts_with("IQ2_M") {
                assert_eq!(ty, Type::IQ2_S)
            }
            if name.starts_with("IQ3_S mix") {
                assert_eq!(ty, Type::IQ3_S)
            }
        }
        assert_eq!(parse_ftype("(guessed) all F32"), Some(1024));
        assert_eq!(default_type(143), Some(Type::PTQ1_0));
        assert_eq!(default_type(38), Some(Type::MXFP4));
        assert_eq!(default_type(39), Some(Type::NVFP4));
        assert!(ftype_name(4).is_none());
    }
}
mod tiny;
pub use tiny::TinyModel;
mod arch;
mod dispatch;
pub use arch::Arch;
mod model;
pub use model::{DenseLayer, Layout, Model, ModelParams, Token, Vocab};
mod tokenizer;
pub use tokenizer::VocabType;

/// Architecture errors used by the loader and graph dispatcher.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// Unknown GGUF architecture or an unavailable graph.
    Arch(String),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Arch(msg) => f.write_str(msg),
        }
    }
}
impl std::error::Error for Error {}
impl Arch {
    /// Resolve this architecture through the same dispatch as Model::load.
    /// Success indicates a builder exists. Individual GGUF variants may still be unsupported.
    pub fn check_graph(self) -> Result<(), Error> {
        dispatch::builder(self).map(drop)
    }
}
