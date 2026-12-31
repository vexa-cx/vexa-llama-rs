use gguf::Value;
use std::io::Result;
use vexa_llama_rs::{Model, ModelParams, VocabType};
fn params() -> ModelParams {
    ModelParams {
        vocab_only: true,
        ..Default::default()
    }
}
#[test]
fn nomic_ugm() -> Result<()> {
    let m = Model::load(
        "../../tests/fixtures/ggml-vocab-nomic-bert-moe.gguf",
        params(),
    )?;
    let v = m.vocab();
    assert_eq!(v.kind(), VocabType::Ugm);
    for (input, expected) in [
        ("  hello\t world  ", "hello world"),
        ("Ｈｅｌｌｏ", "Hello"),
        ("Zürich 水", "Zürich 水"),
        ("cafe\u{301}", "café"),
        ("", ""),
    ] {
        let ids = v.tokenize(input, false)?;
        assert_eq!(ids, v.tokenize(expected, false)?);
        assert_eq!(v.detokenize(&ids, false, false)?, expected.as_bytes());
    }
    assert_eq!(
        v.tokenize("Ｈｅｌｌｏ", false)?,
        [v.id("▁Hello".as_bytes()).unwrap()]
    );
    Ok(())
}
fn synthetic(map: &[u8]) -> Result<Model> {
    let mut m = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    m.tensors.clear();
    m.metadata.retain(|(k, _)| !k.starts_with("tokenizer."));
    let words = [
        "<pad>",
        "</s>",
        "<unk>",
        "a",
        "b",
        "ab",
        "bc",
        "c",
        "é",
        "각",
        "Ạ\u{301}",
    ];
    m.metadata.extend([
        ("tokenizer.ggml.model", Value::Bytes(b"t5")),
        (
            "tokenizer.ggml.tokens",
            Value::Array(
                8,
                words.iter().map(|s| Value::Bytes(s.as_bytes())).collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores",
            Value::Array(
                6,
                [0., 0., 0., -1., -5., -0.1, -1., -5., -1., -1., -1.]
                    .into_iter()
                    .map(Value::F32)
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.normalizer.nfc", Value::Bool(true)),
        (
            "tokenizer.ggml.precompiled_charsmap",
            Value::Array(0, map.iter().copied().map(Value::U8).collect()),
        ),
    ]);
    Model::load_from_reader(m.encode()?.as_slice(), params())
}
#[test]
fn unigram_path() -> Result<()> {
    let m = synthetic(&[])?;
    let v = m.vocab();
    assert_eq!(v.tokenize("abc", true)?, [3, 6, 1]);
    assert_eq!(v.tokenize("ab☃🌱c", false)?, [5, 2, 7]);
    assert_eq!(v.tokenize("e\u{301}각A\u{301}\u{323}", false)?, [8, 9, 10]);
    Ok(())
}
#[test]
fn invalid_charsmap() -> Result<()> {
    for map in [&[1, 2][..], &[4, 0, 0, 0], &[1, 0, 0, 0, 0]] {
        assert!(synthetic(map).is_err())
    }
    let m = synthetic(&[4, 0, 0, 0, 0, 0, 0, 0])?;
    assert!(m.vocab().tokenize("a", false).is_err());
    Ok(())
}
