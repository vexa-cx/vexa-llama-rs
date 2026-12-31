//! Inspect GGUF metadata and check the available weight declarations.
//! Run from the workspace root with an optional GGUF path.
use std::io::Result;
use std::path::PathBuf;
use vexa_llama_rs::{Model, ModelParams};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny.gguf")
        });
    let model = Model::load(
        path,
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )?;
    let arch = model.arch();
    println!(
        "{}  {} tokens  {} architecture fields",
        arch.name(),
        model.vocab().tokens().len(),
        model.hparams()?.len()
    );
    if let Err(e) = arch.check_graph() {
        println!("{e}")
    }
    model.validate_layout()?;
    println!("Known layout checks passed.");
    Ok(())
}
