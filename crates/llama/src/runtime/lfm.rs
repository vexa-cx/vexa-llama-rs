// mirrors: src/models/lfm-base.cpp::build_lfm_shortconv
use super::{Entry, Result, Weights, bad};

fn filter(current: &[f32], history: (&[Entry], &[Entry]), kernel: &[f32], taps: usize) -> Vec<f32> {
    current
        .iter()
        .zip(kernel.chunks_exact(taps))
        .enumerate()
        .map(|(channel, (&v, w))| {
            let len = history.0.len() + history.1.len();
            let old = len.min(taps - 1);
            let mut sum = 0.;
            for (row, weight) in history
                .0
                .iter()
                .chain(history.1)
                .skip(len - old)
                .zip(&w[taps - 1 - old..])
            {
                sum += row.k[channel] * weight;
            }
            sum + v * w[taps - 1]
        })
        .collect()
}

pub(super) fn step(
    w: &Weights,
    p: &str,
    input: &[f32],
    history: (&[Entry], &[Entry]),
    taps: usize,
) -> Result<(Vec<f32>, Entry)> {
    let d = input.len();
    let bcx = w.linear(&format!("{p}.shortconv.in_proj"), input, None)?;
    if d.checked_mul(3) != Some(bcx.len()) {
        return Err(bad("shortconv projection"));
    }
    let (b, cx) = bcx.split_at(d);
    let (c, x) = cx.split_at(d);
    let k: Vec<_> = b.iter().zip(x).map(|(b, x)| b * x).collect();
    let kernel = w.expect(&format!("{p}.shortconv.conv.weight"), &[taps, d])?;
    let mut y = filter(&k, history, kernel, taps);
    for (v, g) in y.iter_mut().zip(c) {
        *v *= g;
    }
    Ok((
        w.linear(&format!("{p}.shortconv.out_proj"), &y, None)?,
        Entry { k, v: vec![] },
    ))
}

#[test]
fn causal_channel_order() {
    let kernel = [1., 2., 3., -1., 4., 5.];
    let row = |a, b| Entry {
        k: vec![a, b],
        v: vec![],
    };
    let past = [row(100., 100.), row(2., 3.), row(5., 7.)];
    assert_eq!(filter(&[11., 13.], (&[], &[]), &kernel, 3), [33., 65.]);
    assert_eq!(
        filter(&[11., 13.], (&past[2..], &[]), &kernel, 3),
        [43., 93.]
    );
    assert_eq!(
        filter(&[11., 13.], past.split_at(2), &kernel, 3),
        [45., 90.]
    );
}
