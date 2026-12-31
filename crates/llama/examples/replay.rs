use vexa_llama_rs::Model;

fn main() -> std::io::Result<()> {
    let model = Model::load("tests/fixtures/tiny.gguf", Default::default())?;
    let mut session = model.session(false)?;
    session.extend(&[1, 50])?;

    let first = session.decode(96)?;
    session.truncate(2);
    let replay = session.decode(96)?;

    assert_eq!(first, replay);
    println!("Replayed {} logits", replay.len());
    Ok(())
}
