use gguf::Value;
use std::io::Result;
use vexa_llama_rs::{Model, ModelParams};
fn model(kind: &'static [u8], words: &[&'static [u8]]) -> Result<Model> {
    let mut m = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    m.tensors.clear();
    m.metadata.retain(|(k, _)| !k.starts_with("tokenizer."));
    m.metadata.extend([
        ("tokenizer.ggml.model", Value::Bytes(kind)),
        (
            "tokenizer.ggml.tokens",
            Value::Array(8, words.iter().map(|w| Value::Bytes(w)).collect()),
        ),
        ("tokenizer.ggml.unknown_token_id", Value::U32(0)),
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
fn rwkv_bytes() -> Result<()> {
    let m = model(
        b"rwkv",
        &[
            b"?", b"a", b"abcd", b"ab", br"\xc3", br"\xa9", br"\n", br"\\", br"\t", br"\r",
        ],
    )?;
    let v = m.vocab();
    let s = "abcdabaé\n\\\t\r";
    let ids = v.tokenize(s, false)?;
    assert_eq!(ids, [2, 3, 1, 4, 5, 6, 7, 8, 9]);
    assert_eq!(v.detokenize(&ids, false, false)?, s.as_bytes());
    assert_eq!(v.tokenize("abc!", false)?, [3, 0, 0]);
    assert!(model(b"rwkv", &[br"\x0"]).is_err());
    Ok(())
}
#[test]
fn test_chunks() -> Result<()> {
    let m = model(
        b"test",
        &[
            b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9", b"a", b"b", b"c", b"d",
            b"e", b"f",
        ],
    )?;
    let v = m.vocab();
    assert_eq!(v.tokenize("abcdez", false)?, [3, 10]);
    assert_eq!(v.detokenize(&[3, 10, 15], false, false)?, b"3af");
    Ok(())
}
