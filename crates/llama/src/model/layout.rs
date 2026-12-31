//! Static GGUF declarations and common checks, independent of graph execution.
use super::{Arch, HashMap, Model, Result, Value, bert, dense, invalid, io};
use std::collections::HashSet;
#[path = "catalog.rs"]
mod catalog;

#[derive(Clone, Copy, Debug)]
enum Kind {
    F32,
    U32,
    I32,
    Bool,
}
/// Direct declarations from the upstream model loaders. Branch-dependent
/// tensors may appear in the catalog without being required by every file.
#[derive(Clone, Copy, Debug, Default)]
pub struct Layout {
    keys: &'static [&'static str],
    required_keys: &'static [&'static str],
    types: &'static [(&'static str, Kind)],
    patterns: &'static [&'static str],
    required: &'static [&'static str],
    qkv: bool,
}
impl Arch {
    /// Look up the architecture-specific loader declarations in llama-model.cpp.
    pub fn layout(self) -> Layout {
        catalog::layout(self)
    }
}
impl Layout {
    /// Model-specific GGUF keys. Replace %s with the architecture name.
    pub fn keys(self) -> &'static [&'static str] {
        self.keys
    }
    /// Keys read as mandatory outside conditional branches.
    pub fn required_keys(self) -> &'static [&'static str] {
        self.required_keys
    }
    /// Canonical names from llama-arch.cpp, using {i} and {expert} as indices.
    pub fn tensor_patterns(self) -> &'static [&'static str] {
        self.patterns
    }
    /// Direct, unconditional weight declarations, excluding QKV alternatives.
    pub fn required_tensors(self) -> &'static [&'static str] {
        self.required
    }
}
impl Model {
    /// Return all architecture-prefixed metadata with original GGUF types.
    /// New keys are retained even when the graph does not interpret them.
    pub fn hparams(&self) -> Result<HashMap<&str, Value<'_>>> {
        let prefix = format!("{}.", self.arch.name());
        Ok(self
            .gguf()?
            .metadata
            .into_iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .collect())
    }
    /// Validate the loader's known required fields and weights without executing.
    /// Dense and BERT layouts include shape checks. Other layouts check static
    /// declarations only. Use vocab_only when opening a model for inspection.
    pub fn validate_layout(&self) -> Result<()> {
        validate(&self.gguf()?, self.arch, self.vocab.tokens.len())
    }
}
// mirrors: src/llama-model.cpp::load_hparams and load_arch_tensors
pub(super) fn validate(file: &gguf::Model<'_>, arch: Arch, vocab: usize) -> Result<()> {
    let schema = arch.layout();
    if schema.patterns.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("no tensor declarations for {}", arch.name()),
        ));
    }
    let meta: HashMap<_, _> = file.metadata.iter().map(|(k, v)| (*k, v)).collect();
    let key = |s: &str| s.replace("%s", arch.name());
    let uint = |field: &str, default: Option<u32>| {
        let k = format!("{}.{field}", arch.name());
        match meta.get(k.as_str()) {
            Some(Value::U32(n)) => Ok(*n),
            None => default.ok_or_else(|| invalid(&k)),
            _ => Err(invalid(&k)),
        }
    };
    let experts = uint("expert_count", Some(0))?;
    let total = uint("block_count", None)?;
    let layers = total
        .checked_sub(uint("nextn_predict_layers", Some(0))?)
        .ok_or_else(|| invalid(&key("%s.nextn_predict_layers")))?;
    let d = uint("embedding_length", None)?;
    uint("context_length", None)?;
    if !(1..=512).contains(&total) {
        return Err(invalid(&key("%s.block_count")));
    }
    if experts > 1024 {
        return Err(invalid(&key("%s.expert_count")));
    }
    if !(matches!(arch, Arch::HUNYUAN_DENSE | Arch::HUNYUAN_VL) && experts <= 1) {
        let used_key = key("%s.expert_used_count");
        let used = match meta.get(used_key.as_str()) {
            Some(Value::Array(4 | 5, values)) if values.len() == total as usize => {
                let mut max = 0;
                for value in values {
                    let n = match value {
                        Value::U32(n) => *n,
                        Value::I32(n) if *n >= 0 => *n as u32,
                        _ => return Err(invalid(&used_key)),
                    };
                    max = max.max(n);
                }
                max
            }
            _ => uint("expert_used_count", Some(0))?,
        };
        if used > experts || (experts > 0 && used == 0) {
            return Err(invalid(&used_key));
        }
        let groups = uint("expert_group_count", Some(0))?;
        if groups > 0 && (groups >= experts || experts % groups != 0) {
            return Err(invalid(&key("%s.expert_group_count")));
        }
        if groups > 1 && !(1..groups).contains(&uint("expert_group_used_count", None)?) {
            return Err(invalid(&key("%s.expert_group_used_count")));
        }
    }
    if bert::supports(arch) {
        return bert::validate(file, arch, vocab);
    }
    if dense::supports(arch) && experts == 0 {
        return dense::validate(file, arch, vocab).map(drop);
    }
    for field in schema.required_keys {
        let k = key(field);
        if !meta.contains_key(k.as_str()) {
            return Err(invalid(&k));
        }
    }
    for &(field, kind) in schema.types {
        let k = key(field);
        if let Some(value) = meta.get(k.as_str()) {
            let valid = match (kind, *value) {
                (Kind::F32, Value::F32(x)) => x.is_finite(),
                (Kind::U32, Value::U32(_))
                | (Kind::I32, Value::I32(_))
                | (Kind::Bool, Value::Bool(_)) => true,
                _ => false,
            };
            if !valid {
                return Err(invalid(&k));
            }
        }
    }
    for field in [
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
    ] {
        let k = format!("{}.{field}", arch.name());
        if let Some(value) = meta.get(k.as_str()) {
            match value {
                Value::U32(_) => (),
                Value::Array(4 | 5, values) if values.len() == total as usize => (),
                _ => return Err(invalid(&k)),
            }
        }
    }
    let names: HashSet<_> = file.tensors.iter().map(|t| t.name).collect();
    let require = |name: &str| {
        if names.contains(name) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing tensor {name}"),
            ))
        }
    };
    for &pattern in schema.required {
        if pattern.contains("{i}") {
            for i in 0..layers {
                require(&pattern.replace("{i}", &i.to_string()))?
            }
        } else {
            require(pattern)?
        }
    }
    if schema.qkv {
        for i in 0..layers {
            if !names.contains(format!("blk.{i}.attn_qkv.weight").as_str()) {
                for proj in ["q", "k", "v"] {
                    require(&format!("blk.{i}.attn_{proj}.weight"))?
                }
            }
        }
    }
    if schema.required.contains(&"token_embd.weight") && vocab > 0 {
        if let Some(t) = file.tensors.iter().find(|t| t.name == "token_embd.weight") {
            let cols = if matches!(arch, Arch::INKLING2 | Arch::INKLING2_LOOP) {
                u64::from(uint("vocab_size", None)?)
            } else {
                vocab as u64
            };
            if t.dims != [u64::from(d), cols] {
                return Err(invalid("token_embd.weight"));
            }
        }
    }
    Ok(())
}
