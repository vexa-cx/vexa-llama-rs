//! Scalar ggml CPU operations. Matrix products use ggml's row-dot convention.
//! ```
//! use ggml::{Backend,Graph,Tensor,Op,Params};
//! let mut g=Graph::default();
//! let x=g.input(Tensor::new("x",[1;4],vec![3.])?);
//! g.push(Op::SCALE,&[x],Params::Scalar(2.))?;
//! vexa_ggml_cpu::Cpu.compute(&g)?;
//! assert_eq!(g.output()?.values(),[6.]);
//! # Ok::<(),std::io::Error>(())
//! ```
#![deny(missing_docs)]
#![forbid(unsafe_code)]
use ggml::{Backend, Buffer, Graph, Node, Op, Params, Support, Tensor, Type};
use std::io::{Error, Result};
/// Reference implementation of ggml_backend_cpu.
pub struct Cpu;
mod attention;
fn invalid() -> Error {
    Error::other("unsupported operation, arguments or shape")
}
impl Backend for Cpu {
    fn name(&self) -> &str {
        "CPU"
    }
    fn supports(&self, op: Op, dtype: Type) -> Support {
        use Op::*;
        if dtype == Type::F32
            && matches!(
                op,
                NONE | ADD
                    | MUL
                    | GLU
                    | UNARY
                    | SCALE
                    | RMS_NORM
                    | SOFT_MAX
                    | GET_ROWS
                    | CONCAT
                    | MUL_MAT
                    | FLASH_ATTN_EXT
                    | ROPE
                    | DUP
                    | CONT
                    | CPY
                    | TRANSPOSE
                    | RESHAPE
                    | VIEW
                    | PERMUTE
            )
        {
            Support::Native
        } else {
            Support::Unsupported
        }
    }
    fn alloc(&self, n: usize, a: usize) -> Result<Buffer> {
        if !a.is_power_of_two() {
            return Err(invalid());
        }
        let len = n.checked_add(a - 1).ok_or_else(invalid)?;
        let mut storage = Vec::<u8>::new();
        storage.try_reserve_exact(len).map_err(Error::other)?;
        storage.resize(len, 0);
        let start = storage.as_ptr().align_offset(a);
        storage.truncate(start + n);
        Ok(Buffer { storage, start })
    }
    fn set_tensor(&self, t: &Tensor, b: &mut Buffer) -> Result<()> {
        let data = t.values();
        let dst = b
            .storage
            .get_mut(b.start..)
            .and_then(|s| s.get_mut(..data.len() * 4))
            .ok_or_else(invalid)?;
        for (out, x) in dst.chunks_exact_mut(4).zip(data) {
            out.copy_from_slice(&x.to_ne_bytes())
        }
        Ok(())
    }
    fn get_tensor(&self, b: &Buffer, t: &mut Tensor) -> Result<()> {
        let size = t.ne().iter().product::<usize>() * 4;
        let src = b
            .storage
            .get(b.start..)
            .and_then(|s| s.get(..size))
            .ok_or_else(invalid)?;
        *t = Tensor::new(
            t.name(),
            t.ne(),
            src.chunks_exact(4)
                .map(|s| f32::from_ne_bytes([s[0], s[1], s[2], s[3]]))
                .collect(),
        )?;
        Ok(())
    }
    fn compute(&self, g: &Graph) -> Result<()> {
        g.run(|n, v| kernel(n, v, None))
    }
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
// mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_rms_norm_f32,
// ggml_compute_forward_soft_max_f32, rotate_pairs and ggml-cpu.c::ggml_compute_forward_mul_mat
fn kernel(n: &Node, values: &[Tensor], pool: Option<&Scheduler>) -> Result<Tensor> {
    use Op::*;
    if n.op == FLASH_ATTN_EXT {
        if let (&[q, k, v], Params::Scalar(s)) = (n.inputs.as_slice(), &n.params) {
            return attention::causal(&values[q], &values[k], &values[v], *s);
        }
        return Err(invalid());
    }
    let binary = matches!(n.op, ADD | MUL | GLU | MUL_MAT | CONCAT);
    if n.inputs.len() != 1 + usize::from(binary) {
        return Err(invalid());
    }
    let a = &values[n.inputs[0]];
    let mut shape = a.ne();
    let [width, rows, heads, batches] = shape;
    match (n.op, &n.params) {
        (TRANSPOSE, _) => return Ok(a.transpose()),
        (RESHAPE, Params::Axes(d)) => return a.reshape(*d),
        (PERMUTE, Params::Axes(d)) => return a.permute(*d),
        (VIEW, Params::View(d, s, o)) => return a.view(*d, *s, *o),
        _ => {}
    }
    let mut x = a.values();
    match (n.op, &n.params) {
        (DUP | CONT | CPY, _) => {}
        (SCALE, Params::Scalar(s)) => x.iter_mut().for_each(|v| *v *= s),
        (UNARY, _) => x.iter_mut().for_each(|v| *v = silu(*v)),
        (RMS_NORM, Params::Scalar(eps)) if *eps >= 0. => {
            for row in x.chunks_exact_mut(width) {
                let sum: f64 = row.iter().map(|v| f64::from(v * v)).sum();
                let factor = 1. / ((sum / width as f64) as f32 + eps).sqrt();
                for v in row {
                    *v *= factor
                }
            }
        }
        (SOFT_MAX, _) => {
            for row in x.chunks_exact_mut(width) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for v in &mut *row {
                    *v = (*v - max).exp();
                    sum += f64::from(*v)
                }
                if !sum.is_finite() || sum == 0. {
                    return Err(invalid());
                }
                for v in row {
                    *v *= (1. / sum) as f32
                }
            }
        }
        (ROPE, Params::Rope(pos, base, neox))
            if width % 2 == 0 && *base > 0. && pos.len() == heads =>
        {
            let scale = base.powf(-2. / width as f32);
            for (i, row) in x.chunks_exact_mut(width).enumerate() {
                let mut angle = pos[i / rows % heads] as f32;
                for k in 0..width / 2 {
                    let (p, q) = if *neox {
                        (k, k + width / 2)
                    } else {
                        (2 * k, 2 * k + 1)
                    };
                    let (s, c) = angle.sin_cos();
                    (row[p], row[q]) = (row[p] * c - row[q] * s, row[p] * s + row[q] * c);
                    angle *= scale
                }
            }
        }
        (GET_ROWS, Params::Rows(ids)) if heads * batches == 1 => {
            let mut out = vec![];
            for &id in ids {
                if id >= rows {
                    return Err(invalid());
                }
                out.extend_from_slice(&x[id * width..(id + 1) * width])
            }
            shape[1] = ids.len();
            x = out
        }
        _ if binary => {
            let b = &values[n.inputs[1]];
            let d = b.ne();
            let y = b.values();
            match (n.op, &n.params) {
                (MUL_MAT, _) if d[0] == width && d[2] % heads == 0 && d[3] % batches == 0 => {
                    let serial;
                    let scheduler = match pool {
                        Some(p) => p,
                        None => {
                            serial = Scheduler::new(1)?;
                            &serial
                        }
                    };
                    x = scheduler.product(x, y, shape, d)?;
                    shape = [rows, d[1], d[2], d[3]];
                }
                (CONCAT, Params::Axis(axis))
                    if *axis < 4 && (0..4).all(|i| i == *axis || shape[i] == d[i]) =>
                {
                    let mut out = vec![];
                    for (l, r) in x
                        .chunks_exact(shape[..=*axis].iter().product())
                        .zip(y.chunks_exact(d[..=*axis].iter().product()))
                    {
                        out.extend_from_slice(l);
                        out.extend_from_slice(r)
                    }
                    shape[*axis] += d[*axis];
                    x = out
                }
                (ADD | MUL | GLU, _) if (0..4).all(|i| shape[i] % d[i] == 0) => {
                    for (mut i, v) in x.iter_mut().enumerate() {
                        let mut j = 0;
                        let mut stride = 1;
                        for k in 0..4 {
                            j += i % shape[k] % d[k] * stride;
                            i /= shape[k];
                            stride *= d[k]
                        }
                        *v = match n.op {
                            ADD => *v + y[j],
                            MUL => *v * y[j],
                            _ => silu(*v) * y[j],
                        }
                    }
                }
                _ => return Err(invalid()),
            }
        }
        _ => return Err(invalid()),
    }
    Tensor::new("", shape, x)
}
/// Reference block codecs from ggml-quants.c.
pub mod quant;

mod scheduler;
pub use scheduler::Scheduler;
