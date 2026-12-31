//! Safe F32 tensors and topologically ordered ggml graphs.
//! ```
//! let t = vexa_ggml::Tensor::new("x",[2,1,1,1],vec![1.,2.])?;
//! assert_eq!(t.transpose().ne(),[1,2,1,1]);
//! # Ok::<(),std::io::Error>(())
//! ```
#![deny(missing_docs)]
#![forbid(unsafe_code)]
mod types;
use std::{
    io::{Error, Result},
    sync::{Arc, RwLock},
};
pub use types::*;
fn invalid() -> Error {
    Error::other("invalid tensor layout or graph input")
}
/// ggml_tensor with shared immutable F32 storage and byte strides.
#[derive(Clone, Debug)]
pub struct Tensor {
    name: String,
    ne: [usize; 4],
    nb: [usize; 4],
    offset: usize,
    data: Arc<[f32]>,
}
impl Tensor {
    /// Allocate a contiguous ggml_new_tensor with checked dimensions.
    pub fn new(name: &str, ne: [usize; 4], data: Vec<f32>) -> Result<Self> {
        let mut stride = 4usize;
        let mut nb = [0; 4];
        for i in 0..4 {
            nb[i] = stride;
            stride = stride.checked_mul(ne[i]).ok_or_else(invalid)?
        }
        if stride == 0 || stride / 4 != data.len() || name.len() >= 64 {
            return Err(invalid());
        }
        Ok(Self {
            name: name.into(),
            ne,
            nb,
            offset: 0,
            data: data.into(),
        })
    }
    /// ggml_get_name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// ggml_tensor::ne.
    pub fn ne(&self) -> [usize; 4] {
        self.ne
    }
    /// ggml_tensor::nb in bytes.
    pub fn nb(&self) -> [usize; 4] {
        self.nb
    }
    /// ggml_view_4d with relative byte offset and strides.
    pub fn view(&self, ne: [usize; 4], nb: [usize; 4], delta: usize) -> Result<Self> {
        let offset = self.offset.checked_add(delta).ok_or_else(invalid)?;
        let mut end = offset;
        let mut bytes = 4usize;
        for i in 0..4 {
            bytes = bytes.checked_mul(ne[i]).ok_or_else(invalid)?;
            if ne[i] == 0 || nb[i] % 4 != 0 {
                return Err(invalid());
            }
            end = end
                .checked_add((ne[i] - 1).checked_mul(nb[i]).ok_or_else(invalid)?)
                .ok_or_else(invalid)?;
        }
        if delta % 4 != 0 || end / 4 >= self.data.len() || bytes > isize::MAX as usize {
            return Err(invalid());
        }
        Ok(Self {
            ne,
            nb,
            offset,
            ..self.clone()
        })
    }
    /// ggml_permute. Each source axis specifies its destination.
    pub fn permute(&self, axes: [usize; 4]) -> Result<Self> {
        let mut t = self.clone();
        let mut seen = [false; 4];
        for (i, j) in axes.into_iter().enumerate() {
            if j >= 4 || seen[j] {
                return Err(invalid());
            }
            seen[j] = true;
            t.ne[j] = self.ne[i];
            t.nb[j] = self.nb[i]
        }
        Ok(t)
    }
    /// ggml_transpose swaps the first two axes without copying.
    pub fn transpose(&self) -> Self {
        let mut t = self.clone();
        t.ne.swap(0, 1);
        t.nb.swap(0, 1);
        t
    }
    /// ggml_cont in logical element order.
    pub fn values(&self) -> Vec<f32> {
        (0..self.ne.iter().product())
            .map(|mut n: usize| {
                let mut p = self.offset;
                for i in 0..4 {
                    p += n % self.ne[i] * self.nb[i];
                    n /= self.ne[i]
                }
                self.data[p / 4]
            })
            .collect()
    }
    /// ggml_reshape_4d on contiguous input.
    pub fn reshape(&self, ne: [usize; 4]) -> Result<Self> {
        let mut nb = [4; 4];
        let mut old = 4usize;
        let mut new = 4usize;
        for i in 0..4 {
            if self.ne[i] > 1 && old != self.nb[i] {
                return Err(invalid());
            }
            old *= self.ne[i];
            nb[i] = new;
            new = new.checked_mul(ne[i]).ok_or_else(invalid)?
        }
        if old != new {
            return Err(invalid());
        }
        self.view(ne, nb, 0)
    }
}
/// Parameters for the supported ggml graph operations.
#[derive(Clone, Debug)]
pub enum Params {
    /// No parameters.
    None,
    /// Scale factor or RMS epsilon.
    Scalar(f32),
    /// Row indices.
    Rows(Vec<usize>),
    /// Rotary positions, frequency base and NeoX pairing flag.
    Rope(Vec<i32>, f32, bool),
    /// Destination dimensions or permutation.
    Axes([usize; 4]),
    /// View dimensions, byte strides and offset.
    View([usize; 4], [usize; 4], usize),
    /// Concatenation dimension.
    Axis(usize),
}
/// ggml_cgraph instruction with source indices into earlier nodes.
pub struct Node {
    /// ggml_tensor::op.
    pub op: Op,
    /// Typed ggml_tensor::op_params.
    pub params: Params,
    /// ggml_tensor::src indices.
    pub inputs: Vec<usize>,
    /// Constant leaf for GGML_OP_NONE.
    pub leaf: Option<Tensor>,
}
/// ggml_context arena and its forward graph.
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
    output: RwLock<Option<Tensor>>,
}
impl Graph {
    /// Add a constant tensor to the arena.
    pub fn input(&mut self, t: Tensor) -> usize {
        self.output = RwLock::new(None);
        self.nodes.push(Node {
            op: Op::NONE,
            params: Params::None,
            inputs: vec![],
            leaf: Some(t),
        });
        self.nodes.len() - 1
    }
    /// Append a ggml_build_forward_expand operation in dependency order.
    pub fn push(&mut self, op: Op, inputs: &[usize], params: Params) -> Result<usize> {
        if inputs.is_empty() || inputs.iter().any(|&i| i >= self.nodes.len()) || op == Op::NONE {
            return Err(invalid());
        }
        self.output = RwLock::new(None);
        self.nodes.push(Node {
            op,
            params,
            inputs: inputs.to_vec(),
            leaf: None,
        });
        Ok(self.nodes.len() - 1)
    }
    /// Evaluate nodes and publish the last tensor after all kernels succeed.
    pub fn run(&self, kernel: impl Fn(&Node, &[Tensor]) -> Result<Tensor>) -> Result<()> {
        let mut results = vec![];
        for node in &self.nodes {
            let t = match &node.leaf {
                Some(t) => t.clone(),
                None => kernel(node, &results)?,
            };
            results.push(t)
        }
        let last = results.pop().ok_or_else(invalid)?;
        *self.output.write().map_err(|_| invalid())? = Some(last);
        Ok(())
    }
    /// Read the most recently completed graph output.
    pub fn output(&self) -> Result<Tensor> {
        self.output
            .read()
            .map_err(|_| invalid())?
            .clone()
            .ok_or_else(invalid)
    }
}
/// ggml_backend_buffer storage.
pub struct Buffer {
    /// Underlying byte storage.
    pub storage: Vec<u8>,
    /// Aligned region start.
    pub start: usize,
}
/// ggml_backend_dev_supports_op result.
#[derive(PartialEq, Debug)]
pub enum Support {
    /// Device kernel.
    Native,
    /// Dispatch through CPU.
    CpuFallback,
    /// No available implementation.
    Unsupported,
}
/// Device dispatch following ggml_backend_i.
pub trait Backend: Send + Sync {
    /// Device name.
    fn name(&self) -> &str;
    /// Allocate aligned bytes.
    fn alloc(&self, nbytes: usize, align: usize) -> Result<Buffer>;
    /// Upload logical tensor data.
    fn set_tensor(&self, t: &Tensor, buf: &mut Buffer) -> Result<()>;
    /// Download into a contiguous tensor.
    fn get_tensor(&self, buf: &Buffer, t: &mut Tensor) -> Result<()>;
    /// Execute a graph.
    fn compute(&self, g: &Graph) -> Result<()>;
    /// Query operation availability.
    fn supports(&self, op: Op, dtype: Type) -> Support;
}
