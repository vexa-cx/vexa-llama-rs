//! Single-backend scheduling and contiguous matrix products.
use super::{invalid, kernel, quant};
use ggml::{Graph, Tensor, Type};
use std::{
    io::{Error, Result},
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

type Job = Box<dyn FnOnce() + Send>;
struct Worker {
    tx: mpsc::Sender<Job>,
    handle: JoinHandle<()>,
}
/// Reusable CPU workers following ggml_threadpool_new. The caller is thread zero.
/// ```
/// use vexa_ggml_cpu::Scheduler;
/// let pool=Scheduler::new(2)?;
/// let weights=vexa_ggml_cpu::quant::encode_row(ggml::Type::F16,&[1.,2.,3.,4.])?;
/// let result=pool.mul_mat(ggml::Type::F16,2,&weights,&[2.,1.])?;
/// assert_eq!(result.values(),[4.,10.]);
/// # Ok::<(),std::io::Error>(())
/// ```
pub struct Scheduler {
    workers: Vec<Worker>,
}
impl Drop for Scheduler {
    fn drop(&mut self) {
        for Worker { tx, handle } in self.workers.drain(..) {
            drop(tx);
            let _ = handle.join();
        }
    }
}
impl Scheduler {
    /// Create a pool with a positive thread count, including the calling thread.
    pub fn new(n_threads: usize) -> Result<Self> {
        if n_threads == 0 {
            return Err(invalid());
        }
        let mut pool = Self { workers: vec![] };
        pool.workers
            .try_reserve_exact(n_threads - 1)
            .map_err(Error::other)?;
        for i in 1..n_threads {
            let (tx, rx) = mpsc::channel::<Job>();
            let handle = thread::Builder::new()
                .name(format!("ggml-{i}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        job()
                    }
                })?;
            pool.workers.push(Worker { tx, handle })
        }
        Ok(pool)
    }
    /// Number of execution lanes per graph invocation.
    pub fn n_threads(&self) -> usize {
        self.workers.len() + 1
    }
    /// Execute a ggml_cgraph in dependency order, splitting matrix products across workers.
    pub fn compute(&self, g: &Graph) -> Result<()> {
        g.run(|node, values| kernel(node, values, Some(self)))
    }
    /// Multiply encoded weight rows by contiguous F32 columns, preserving ggml's
    /// fastest dimension first. This scalar path expands the weights once per call.
    pub fn mul_mat(
        &self,
        ty: Type,
        width: usize,
        weights: &[u8],
        columns: &[f32],
    ) -> Result<Tensor> {
        let (block, bytes) = ty.layout();
        if width == 0
            || width % block as usize != 0
            || columns.is_empty()
            || columns.len() % width != 0
        {
            return Err(invalid());
        }
        let stride = (width / block as usize)
            .checked_mul(bytes as usize)
            .ok_or_else(invalid)?;
        if weights.is_empty() || weights.len() % stride != 0 {
            return Err(invalid());
        }
        let rows = weights.len() / stride;
        let cols = columns.len() / width;
        let values = self.product(
            quant::decode_row(ty, weights)?,
            columns.to_vec(),
            [width, rows, 1, 1],
            [width, cols, 1, 1],
        )?;
        Tensor::new("", [rows, cols, 1, 1], values)
    }
    // mirrors: ggml/src/ggml-cpu/ggml-cpu.c::ggml_compute_forward_mul_mat_one_chunk
    pub(super) fn product(
        &self,
        x: Vec<f32>,
        y: Vec<f32>,
        a: [usize; 4],
        b: [usize; 4],
    ) -> Result<Vec<f32>> {
        let [width, rows, heads, batches] = a;
        let len = rows.checked_mul(y.len() / width).ok_or_else(invalid)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(Error::other)?;
        let chunk = len.div_ceil(self.n_threads());
        let run = Arc::new(move |start: usize, end: usize| {
            let mut results = Vec::with_capacity(end - start);
            for i in start..end {
                let col = i / rows;
                let head = (col / b[1]) % b[2];
                let batch = col / b[1] / b[2];
                let group = batch / (b[3] / batches) * heads + head / (b[2] / heads);
                let offset = (group * rows + i % rows) * width;
                let lhs = &x[offset..offset + width];
                let rhs = &y[col * width..(col + 1) * width];
                results.push(
                    lhs.iter()
                        .zip(rhs)
                        .map(|(p, q)| f64::from(p * q))
                        .sum::<f64>() as f32,
                )
            }
            results
        });
        let mut pending = Vec::new();
        for (worker, start) in self.workers.iter().zip((chunk..len).step_by(chunk)) {
            let task = run.clone();
            let (tx, rx) = mpsc::sync_channel(1);
            worker
                .tx
                .send(Box::new(move || {
                    let _ = tx.send(task(start, (start + chunk).min(len)));
                }))
                .map_err(|_| invalid())?;
            pending.push(rx)
        }
        out.extend(run(0, chunk));
        for rx in pending {
            out.extend(rx.recv().map_err(Error::other)?)
        }
        Ok(out)
    }
}
