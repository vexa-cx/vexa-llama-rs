use super::{Result, Tensor, invalid};
// mirrors: ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_flash_attn_ext_f16_one_chunk
// Single-head F32 specialization with a causal mask and no sinks or soft cap.
pub(super) fn causal(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
    let [width, n, h, b] = q.ne();
    if h != 1 || b != 1 || k.ne() != q.ne() || v.ne() != q.ne() || !scale.is_finite() {
        return Err(invalid());
    }
    let q = q.values();
    let k = k.values();
    let v = v.values();
    let mut result = vec![0.; n * width];
    for (i, (query, row)) in q
        .chunks_exact(width)
        .zip(result.chunks_exact_mut(width))
        .enumerate()
    {
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.;
        for (key, value) in k.chunks_exact(width).zip(v.chunks_exact(width)).take(i + 1) {
            let score = query
                .iter()
                .zip(key)
                .map(|(x, y)| f64::from(x * y))
                .sum::<f64>() as f32
                * scale;
            let next = max.max(score);
            let old = (max - next).exp();
            let weight = (score - next).exp();
            for (out, v) in row.iter_mut().zip(value) {
                *out = *out * old + v * weight
            }
            sum = sum * old + weight;
            max = next;
        }
        if !sum.is_finite() || sum == 0. {
            return Err(invalid());
        }
        for v in row {
            *v /= sum
        }
    }
    Tensor::new("", [width, n, 1, 1], result)
}
