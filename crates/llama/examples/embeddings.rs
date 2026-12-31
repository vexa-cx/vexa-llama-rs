//! Mean-pooled cosine similarity. Pass a model path and two strings or use the fixture IDs.
mod support;
use vexa_llama_rs::{BatchExt, Context, ContextParams, Pooling};
fn main() -> std::io::Result<()> {
    let model = support::model()?;
    let mut ctx = Context::new(
        &model,
        ContextParams {
            n_seq_max: 2,
            embeddings: true,
            pooling: Pooling::Mean,
            ..Default::default()
        },
    )?;
    let mut batch = BatchExt::default();
    for (i, default) in [vec![1, 2], vec![1, 3]].into_iter().enumerate() {
        let ids = match std::env::args().nth(i + 2) {
            Some(t) => model.vocab().tokenize(&t, true)?,
            None => default,
        };
        if ids.is_empty() {
            return Err(std::io::Error::other("empty input"));
        }
        batch.rows.extend(BatchExt::prompt(&ids, i).rows)
    }
    ctx.process(&batch)?;
    let a = ctx.embedding_seq(0).unwrap();
    let b = ctx.embedding_seq(1).unwrap();
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(i, j)| i * j).sum::<f32>();
    let norm = (dot(a, a) * dot(b, b)).sqrt();
    if norm == 0. {
        return Err(std::io::Error::other("zero norm"));
    }
    println!("cosine = {}", dot(a, b) / norm);
    Ok(())
}
