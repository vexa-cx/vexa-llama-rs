use std::io::Result;
use vexa_llama_rs::{Arch, Model, ModelParams};
#[test]
fn architecture_names() -> Result<()> {
    assert_eq!(Arch::ALL.len(), 188);
    for &arch in Arch::ALL {
        assert_eq!(arch.name().parse::<Arch>()?, arch)
    }
    assert!("(unknown)".parse::<Arch>().is_err());
    Ok(())
}
#[test]
fn bert_vocab() -> Result<()> {
    let raw = include_bytes!("../../../tests/fixtures/ggml-vocab-bert-bge.gguf");
    let m = Model::load_from_reader(
        &raw[..],
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )?;
    assert_eq!(m.arch(), Arch::BERT);
    let v = m.vocab();
    assert!(v.tokens().len() > 10000);
    for (i, t) in v.tokens().iter().enumerate() {
        assert_eq!(v.id(&t.text), Some(i))
    }
    assert!(m.greedy(&[1], 1, false).is_err());
    let mut saved = vec![];
    m.save(&mut saved)?;
    assert_eq!(saved.as_slice(), raw);
    Ok(())
}
#[test]
fn tiny_loader() -> Result<()> {
    let m = Model::load("../../tests/fixtures/tiny.gguf", Default::default())?;
    assert_eq!(m.greedy(&[1], 3, true)?, [50, 96, 44]);
    let mut file = m.gguf()?;
    file.tensors.remove(2);
    let err = Model::load_from_reader(file.encode()?.as_slice(), Default::default())
        .err()
        .unwrap();
    assert!(err.to_string().contains("blk.0.attn_q.weight"));
    Ok(())
}
