//! One turn with a fixed role template and deterministic top-k/top-p sampling.
//! Pass a GGUF path and a message. Without arguments the fixture prints token IDs.
mod support;
use vexa_llama_rs::{BatchExt, Context};
fn sample(logits: &[f32], seed: &mut u32) -> usize {
    let mut ranked: Vec<_> = logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(40);
    let max = ranked[0].1;
    let mut total = 0.;
    for (_, v) in &mut ranked {
        *v = (*v - max).exp();
        total += *v
    }
    let mut sum = 0.;
    let mut keep = 0;
    for (_, v) in &ranked {
        sum += v;
        keep += 1;
        if sum >= 0.9 * total {
            break;
        }
    }
    ranked.truncate(keep);
    sum = 0.;
    for (_, v) in &mut ranked {
        *v = v.powf(1. / 0.8);
        sum += *v
    }
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    let mut draw = (*seed as f64 / 4294967296.) as f32 * sum;
    for &(id, v) in &ranked {
        draw -= v;
        if draw <= 0. {
            return id;
        }
    }
    ranked[keep - 1].0
}
fn main() -> std::io::Result<()> {
    let model = support::model()?;
    let mut ctx = Context::new(&model, Default::default())?;
    let message = std::env::args().nth(2);
    let ids = match &message {
        Some(text) => model
            .vocab()
            .tokenize(&format!("User: {text}\nAssistant:"), true)?,
        None => vec![1],
    };
    let mut batch = BatchExt::prompt(&ids, 0);
    let mut out = vec![];
    let mut seed = 42;
    for _ in 0..16 {
        ctx.process(&batch)?;
        let id = sample(ctx.logits(0).unwrap(), &mut seed);
        out.push(id);
        batch = BatchExt::prompt(&[id], 0)
    }
    if message.is_some() {
        println!(
            "{}",
            String::from_utf8_lossy(&model.vocab().detokenize(&out, true, false)?)
        )
    } else {
        println!("{out:?}")
    }
    Ok(())
}
