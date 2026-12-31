//! Greedy diffusion continuation from a tokenized prompt.
use std::io::{Error, ErrorKind, Result};
use vexa_llama_rs::{DiffusionSchedule, Model};
fn main() -> Result<()> {
    let usage = || {
        Error::new(
            ErrorKind::InvalidInput,
            "usage: denoise MODEL.gguf MASK_ID LENGTH STEPS PROMPT_ID ...",
        )
    };
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(usage)?;
    let values = args
        .map(|arg| arg.parse::<usize>().map_err(|_| usage()))
        .collect::<Result<Vec<_>>>()?;
    let [mask, length, steps, prompt @ ..] = values.as_slice() else {
        return Err(usage());
    };
    let model = Model::load(path, Default::default())?;
    let generated = model.diffusion_generate(
        prompt,
        *mask,
        *length,
        *steps,
        DiffusionSchedule::Timesteps(0.001),
        0.,
    )?;
    println!("{generated:?}");
    Ok(())
}
