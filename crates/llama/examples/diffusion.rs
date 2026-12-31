//! Print the highest-scoring token at one position in a masked sequence.
use std::io::{Error, ErrorKind, Result};
use vexa_llama_rs::Model;

fn main() -> Result<()> {
    let usage = || {
        Error::new(
            ErrorKind::InvalidInput,
            "usage: diffusion MODEL.gguf POSITION TOKEN_ID [TOKEN_ID ...]",
        )
    };
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(usage)?;
    let position: usize = args
        .next()
        .ok_or_else(usage)?
        .parse()
        .map_err(|_| usage())?;
    let ids = args
        .map(|arg| arg.parse::<usize>().map_err(|_| usage()))
        .collect::<Result<Vec<_>>>()?;
    if position >= ids.len() {
        return Err(usage());
    }
    let model = Model::load(path, Default::default())?;
    let scores = model.diffusion_logits(&ids)?;
    let (token, score) = scores[position]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "empty vocabulary"))?;
    println!("position {position} -> token {token} (logit {score})");
    Ok(())
}
