//! Selective state-space layers. History holds pre-convolution samples and scan states.
use super::{CpuGraph, Entry, Result, add, bad, rms};
pub(super) struct Ssm {
    pub inner: usize,
    pub kernel: usize,
    pub size: usize,
    pub rank: usize,
    pub groups: usize,
    pub second: bool,
    pub normalize: bool,
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
impl Ssm {
    // mirrors: src/models/mamba-base.cpp::build_mamba_layer and build_mamba2_layer
    pub fn step(
        &self,
        g: &CpuGraph,
        p: &str,
        input: &[f32],
        history: &[Entry],
    ) -> Result<(Vec<f32>, Entry)> {
        let Self {
            inner: n,
            kernel: k,
            size: s,
            rank: r,
            groups: m,
            second,
            normalize,
        } = *self;
        if [n, k, s, r, m].contains(&0) || second && (r % m != 0 || n % r != 0) {
            return Err(bad("SSM dimensions"));
        }
        let linear = |name: &str, x: &[f32]| g.w.linear(&format!("{p}.ssm_{name}"), x, None);
        let get = |name: &str, dims: &[usize]| g.w.expect(&format!("{p}.ssm_{name}"), dims);
        let projected = linear("in", input)?;
        let both = s
            .checked_mul(m)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad(p))?;
        let channels = n
            .checked_add(if second { both } else { 0 })
            .ok_or_else(|| bad(p))?;
        if projected
            .len()
            .checked_sub(n)
            .and_then(|v| v.checked_sub(channels))
            != Some(if second { r } else { 0 })
        {
            return Err(bad("SSM input"));
        }
        let (raw, z) = if second {
            (&projected[n..n + channels], &projected[..n])
        } else {
            projected.split_at(n)
        };
        let conv = get("conv1d.weight", &[k, channels])?;
        let bias = if matches!(
            g.arch,
            crate::Arch::FALCON_H1
                | crate::Arch::NEMOTRON_H
                | crate::Arch::NEMOTRON_H_MOE
                | crate::Arch::GRANITE_HYBRID
        ) && !g.w.has(&format!("{p}.ssm_conv1d.bias"))
        {
            None
        } else {
            Some(get("conv1d.bias", &[channels])?)
        };
        let mut mix = vec![0.; channels];
        for (i, row) in conv.chunks_exact(k).enumerate() {
            let mut value = raw[i] * row[k - 1];
            for (e, c) in history.iter().rev().zip(row[..k - 1].iter().rev()) {
                value += e.k[i] * c
            }
            mix[i] = silu(value + bias.map_or(0., |b| b[i]))
        }
        let (dt, bc, a, d) = if second {
            let mut dt = projected[n + channels..].to_vec();
            add(&mut dt, get("dt.bias", &[r])?)?;
            (dt, mix.split_off(n), get("a", &[1, r])?, get("d", &[1, r])?)
        } else {
            let mut split = linear("x", &mix)?;
            if split.len().checked_sub(r) != Some(both) {
                return Err(bad("SSM B/C"));
            }
            let mut bc = split.split_off(r);
            if normalize {
                let (b, c) = bc.split_at_mut(s);
                for (name, v) in [("dt", split.as_mut_slice()), ("b", b), ("c", c)] {
                    let w =
                        g.w.optional(&format!("{p}.ssm_{name}_norm.weight"), v.len())?;
                    if let Some(w) = w {
                        rms(v, g.eps, w)
                    } else {
                        rms(v, g.eps, &vec![1.; v.len()])
                    }
                }
            }
            (
                linear("dt", &split)?,
                bc,
                get("a", &[s, n])?,
                get("d", &[n])?,
            )
        };
        if dt.len() != d.len() {
            return Err(bad("SSM time step"));
        }
        // mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_ssm_scan_f32
        let len = n.checked_mul(s).ok_or_else(|| bad(p))?;
        let mut state = if let Some(e) = history.last() {
            e.v.clone()
        } else {
            let mut v = vec![];
            v.try_reserve_exact(len).map_err(|_| bad(p))?;
            v.resize(len, 0.);
            v
        };
        let mut y = vec![0.; n];
        for (i, row) in state.chunks_exact_mut(s).enumerate() {
            let h = if second { i / (n / r) } else { i };
            let off = i / (n / m) * s;
            let step = dt[h].max(0.) + (-dt[h].abs()).exp().ln_1p();
            let mut sum = mix[i] * d[h];
            for (j, v) in row.iter_mut().enumerate() {
                let transition = if second { a[h] } else { a[i * s + j] };
                *v = *v * (step * transition).exp() + step * mix[i] * bc[off + j];
                sum += *v * bc[m * s + off + j]
            }
            y[i] = sum * silu(z[i])
        }
        if second && (g.arch != crate::Arch::FALCON_H1 || g.w.has(&format!("{p}.ssm_norm.weight")))
        {
            let weights = get("norm.weight", &[n / m, m])?;
            for (row, w) in y.chunks_exact_mut(n / m).zip(weights.chunks_exact(n / m)) {
                rms(row, g.eps, w)
            }
        }
        Ok((
            linear("out", &y)?,
            Entry {
                k: raw.to_vec(),
                v: state,
            },
        ))
    }
}
