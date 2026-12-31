use gguf::Value;
use std::io::Result;
use vexa_llama_rs::{Model, ModelParams};
fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn load(kind: &[u8], missing: bool) -> Result<Model> {
    let mut m = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    m.tensors.clear();
    m.metadata.retain(|(k, _)| !k.starts_with("tokenizer."));
    let vocab: Vec<_> = include_str!("../../../tests/fixtures/plamo/vocab.txt")
        .lines()
        .map(|line| {
            let (s, f) = line.split_once(' ').unwrap();
            (hex(s), f.parse::<f32>().unwrap())
        })
        .collect();
    let types = (0..vocab.len())
        .map(|i| {
            Value::I32(match i {
                0 => 2,
                256 if missing => 1,
                1..=256 => 6,
                _ => 1,
            })
        })
        .collect();
    m.metadata.extend([
        ("tokenizer.ggml.model", Value::Bytes(kind)),
        (
            "tokenizer.ggml.tokens",
            Value::Array(8, vocab.iter().map(|(s, _)| Value::Bytes(s)).collect()),
        ),
        (
            "tokenizer.ggml.scores",
            Value::Array(6, vocab.iter().map(|(_, f)| Value::F32(*f)).collect()),
        ),
        ("tokenizer.ggml.token_type", Value::Array(5, types)),
    ]);
    Model::load_from_reader(
        m.encode()?.as_slice(),
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )
}
#[test]
fn plamo_reference() -> Result<()> {
    let cases = include_str!("../../../tests/fixtures/plamo/cases.txt");
    assert_eq!(cases.lines().count(), 140);
    for (index, kind) in [b"plamo2", b"plamo3"].iter().enumerate() {
        let model = load(*kind, false)?;
        let v = model.vocab();
        assert!(v.tokenize("", false)?.is_empty());
        for line in cases.lines() {
            let mut fields = line.split('|');
            let input = String::from_utf8(hex(fields.next().unwrap())).unwrap();
            let ids: Vec<usize> = fields
                .nth(index)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let result = v.tokenize(&input, false)?;
            assert_eq!(result, ids, "{:?} {input:?}", v.kind());
            let expected = if index == 0 {
                input.strip_prefix('\u{feff}').unwrap_or(&input).to_owned()
            } else {
                input.replace('\u{ee00}', "")
            };
            assert_eq!(v.detokenize(&result, false, false)?, expected.as_bytes());
        }
    }
    Ok(())
}
#[test]
fn plamo_requires_bytes() {
    let err = load(b"plamo3", true).err().unwrap();
    assert!(err.to_string().contains("<0xFF>"));
}
