//! Evaluate two independent prompts in one call.
mod support;
use vexa_llama_rs::{BatchExt, Context, ContextParams};
fn main() -> std::io::Result<()> {
    let model = support::model()?;
    let mut ctx = Context::new(
        &model,
        ContextParams {
            n_seq_max: 2,
            ..Default::default()
        },
    )?;
    let mut batch = BatchExt::prompt(&[1, 50], 0);
    batch.push(2, 1, true);
    ctx.process(&batch)?;
    for i in 0..ctx.n_outputs() {
        println!(
            "sequence {} -> {}",
            ctx.output_seq(i).unwrap(),
            ctx.greedy(i).unwrap()
        )
    }
    Ok(())
}
