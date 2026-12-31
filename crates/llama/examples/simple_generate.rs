//! Optional arguments are a GGUF path followed by a prompt.
mod support;
use vexa_llama_rs::{BatchExt, Context};
fn main() -> std::io::Result<()> {
    let model = support::model()?;
    let ids = match std::env::args().nth(2) {
        Some(t) => model.vocab().tokenize(&t, true)?,
        None => vec![1],
    };
    let mut ctx = Context::new(&model, Default::default())?;
    let mut batch = BatchExt::prompt(&ids, 0);
    let mut output = vec![];
    for _ in 0..16 {
        ctx.process(&batch)?;
        let id = ctx.greedy(0).expect("prompt output");
        output.push(id);
        batch = BatchExt::prompt(&[id], 0)
    }
    println!("{output:?}");
    if std::env::args().nth(2).is_some() {
        println!(
            "{}",
            String::from_utf8_lossy(&model.vocab().detokenize(&output, true, false)?)
        )
    }
    Ok(())
}
