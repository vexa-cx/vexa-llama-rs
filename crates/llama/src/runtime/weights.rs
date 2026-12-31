//! Scalar CPU weight storage. GGML ne[0] is the contiguous input dimension,
//! ne[1] indexes output rows and ne[2] selects a routed expert.
use super::{Result, bad};
use ggml_cpu::quant::decode_row;
use std::collections::HashMap;

/// Low-rank factor names used in llama-adapter.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraFactor {
    /// Input to low-rank projection.
    A,
    /// Low-rank to output projection.
    B,
}
/// Extract the target tensor name and LoRA factor from a GGUF key.
pub fn lora_target(name: &str) -> Option<(&str, LoraFactor)> {
    let (name, suffix) = name.rsplit_once('.')?;
    if name.is_empty() {
        return None;
    }
    Some((
        name,
        match suffix {
            "lora_a" => LoraFactor::A,
            "lora_b" => LoraFactor::B,
            _ => return None,
        },
    ))
}

pub(super) struct Weight {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

pub(super) struct Weights {
    map: HashMap<String, Weight>,
    threads: usize,
}
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl Weights {
    pub fn load(file: &gguf::Model<'_>, threads: usize, switched: bool) -> Result<Self> {
        if threads == 0 {
            return Err(bad("thread count"));
        }
        let mut map = HashMap::new();
        for t in &file.tensors {
            let dims = t
                .dims
                .iter()
                .map(|&v| usize::try_from(v).map_err(|_| bad(t.name)))
                .collect::<Result<Vec<_>>>()?;
            if dims.contains(&0) {
                return Err(bad(t.name));
            }
            let kind = ggml::Type::try_from(t.dtype)?;
            let data = if file.big_endian {
                let mut bytes = t.data.to_vec();
                swap_blocks(kind, &mut bytes)?;
                decode_row(kind, &bytes)?
            } else {
                decode_row(kind, t.data)?
            };
            if dims.iter().try_fold(1usize, |v, n| v.checked_mul(*n)) != Some(data.len()) {
                return Err(bad(t.name));
            }
            map.insert(t.name.to_owned(), Weight { dims, data });
        }
        let weights = Self { map, threads };
        for name in weights.map.keys() {
            if let Some((target, _)) = lora_target(name) {
                // Stacked Switch projections are checked by Router::validate.
                if switched && !target.ends_with(".weight") {
                    continue;
                }
                let a = weights.get(&format!("{target}.lora_a"))?;
                let b = weights.get(&format!("{target}.lora_b"))?;
                let base = weights.get(target)?;
                if base.dims.len() != 2
                    || a.dims.len() != 2
                    || b.dims != [a.dims[1], base.dims[1]]
                    || a.dims[0] != base.dims[0]
                {
                    return Err(bad(name));
                }
            }
        }
        Ok(weights)
    }
    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
    pub fn get(&self, name: &str) -> Result<&Weight> {
        self.map.get(name).ok_or_else(|| bad(name))
    }
    pub fn expect(&self, name: &str, shape: &[usize]) -> Result<&[f32]> {
        let w = self.get(name)?;
        if w.dims != shape {
            return Err(bad(name));
        }
        Ok(&w.data)
    }
    pub fn optional(&self, name: &str, n: usize) -> Result<Option<&[f32]>> {
        self.has(name).then(|| self.expect(name, &[n])).transpose()
    }
    pub fn row(&self, name: &str, id: usize) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.dims.len() != 2 || id >= t.dims[1] {
            return Err(bad(name));
        }
        let n = t.dims[0];
        Ok(t.data[id * n..(id + 1) * n].to_vec())
    }
    pub(super) fn product(&self, name: &str, x: &[f32], expert: Option<usize>) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.dims.len() != 2 + usize::from(expert.is_some()) || t.dims[0] != x.len() {
            return Err(bad(name));
        }
        let id = expert.unwrap_or(0);
        if id >= t.dims.get(2).copied().unwrap_or(1) {
            return Err(bad(name));
        }
        let n = x.len() * t.dims[1];
        let data = &t.data[id * n..(id + 1) * n];
        let mut out = vec![0.; t.dims[1]];
        let fill = |dst: &mut [f32], rows: &[f32]| {
            for (v, w) in dst.iter_mut().zip(rows.chunks_exact(x.len())) {
                *v = dot(w, x)
            }
        };
        if self.threads <= 1 || n < 262144 {
            fill(&mut out, data)
        } else {
            let block = out.len().div_ceil(self.threads.min(64));
            std::thread::scope(|scope| {
                for (dst, rows) in out.chunks_mut(block).zip(data.chunks(block * x.len())) {
                    scope.spawn(move || fill(dst, rows));
                }
            })
        }
        Ok(out)
    }
    // mirrors: src/llama-graph.cpp::build_lora_mm
    pub fn linear(&self, base: &str, x: &[f32], expert: Option<usize>) -> Result<Vec<f32>> {
        let name = format!("{base}.weight");
        let mut out = self.product(&name, x, expert)?;
        if expert.is_none() {
            if let Some(b) = self.optional(&format!("{base}.bias"), out.len())? {
                super::add(&mut out, b)?
            }
            let a = format!("{name}.lora_a");
            if self.has(&a) {
                let low = self.product(&a, x, None)?;
                let delta = self.product(&format!("{name}.lora_b"), &low, None)?;
                super::add(&mut out, &delta)?;
            }
        }
        Ok(out)
    }
}

// mirrors: gguf-py/gguf/quants.py::BYTESWAP_FIELDS
fn swap_blocks(kind: ggml::Type, bytes: &mut [u8]) -> Result<()> {
    use ggml::Type::*;
    let fields: &[(usize, usize)] = match kind {
        MXFP4 | NVFP4 | F8_E4M3 | I8 => &[],
        F16 | BF16 | I16 | Q1_0 | Q2_0 | Q4_0 | Q8_0 | IQ4_NL => &[(0, 2)],
        I32 | F32 => &[(0, 4)],
        I64 | F64 => &[(0, 8)],
        Q4_1 | Q4_K | Q5_K | IQ4_XS => &[(0, 2), (2, 2)],
        Q5_0 => &[(0, 2), (2, 4)],
        Q5_1 => &[(0, 2), (2, 2), (4, 4)],
        Q2_K => &[(80, 2), (82, 2)],
        Q3_K => &[(108, 2)],
        Q6_K => &[(208, 2)],
        TQ1_0 => &[(52, 2)],
        TQ2_0 => &[(64, 2)],
        PTQ1_0 => &[(26, 2)],
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("big-endian {kind:?}"),
            ));
        }
    };
    let size = kind.layout().1 as usize;
    if bytes.len() % size != 0 {
        return Err(bad("partial endian block"));
    }
    for block in bytes.chunks_exact_mut(size) {
        for &(offset, width) in fields {
            block[offset..offset + width].reverse()
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn endian_fields() -> Result<()> {
        let mut count = 0;
        for kind in (0..=143).filter_map(|i| ggml::Type::try_from(i).ok()) {
            let mut bytes: Vec<_> = (0..kind.layout().1 * 2).map(|i| i as u8).collect();
            let original = bytes.clone();
            if swap_blocks(kind, &mut bytes).is_err() {
                continue;
            }
            if kind == ggml::Type::Q5_1 {
                assert_eq!(&bytes[..9], &[1, 0, 3, 2, 7, 6, 5, 4, 8]);
            }
            if kind == ggml::Type::Q2_K {
                assert_eq!(&bytes[80..85], &[81, 80, 83, 82, 84]);
            }
            swap_blocks(kind, &mut bytes)?;
            assert_eq!(bytes, original);
            count += 1;
        }
        assert_eq!(count, 28);
        Ok(())
    }
}
