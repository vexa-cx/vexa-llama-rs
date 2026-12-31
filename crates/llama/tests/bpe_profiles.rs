use gguf::{Value, keys::*};
use std::io::Result;
use vexa_llama_rs::{Model, ModelParams};
fn load(pre: &str) -> Result<Model> {
    let mut file = gguf::Model::parse(include_bytes!("../../../tests/fixtures/tiny.gguf"))?;
    file.tensors.clear();
    file.metadata
        .retain(|(key, _)| !key.starts_with("tokenizer."));
    let tokens = [
        "<bos>", "1", "2", "3", "12", "123", "a", "b", "ab", "Ã", "©", "Ġ", "!",
    ];
    file.metadata.extend([
        (TOKENIZER_MODEL, Value::Bytes(b"gpt2")),
        (TOKENIZER_PRE, Value::Bytes(pre.as_bytes())),
        (
            TOKENIZER_LIST,
            Value::Array(
                8,
                tokens.iter().map(|s| Value::Bytes(s.as_bytes())).collect(),
            ),
        ),
        (
            TOKENIZER_MERGES,
            Value::Array(8, vec![Value::Bytes(b"1 2"), Value::Bytes(b"12 3")]),
        ),
        (TOKENIZER_BOS_ID, Value::U32(0)),
    ]);
    Model::load_from_reader(
        file.encode()?.as_slice(),
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )
}
#[test]
fn digit_boundaries() -> Result<()> {
    for pre in ["deepseek-v3", "hy_v4", "joyai-llm", "hunyuan-dense"] {
        let model = load(pre)?;
        assert_eq!(model.vocab().tokenize("123123", false)?, [5, 5]);
    }
    assert_eq!(
        load("spark2_5")?.vocab().tokenize("123123", false)?,
        [1, 2, 3, 1, 2, 3]
    );
    Ok(())
}
#[test]
fn profile_defaults() -> Result<()> {
    assert_eq!(load("llama3")?.vocab().tokenize("ab", true)?, [0, 8]);
    assert_eq!(load("minicpm5")?.vocab().tokenize("ab", true)?, [8]);
    assert_eq!(load("smaug-bpe")?.vocab().tokenize("ab", true)?, [6, 7]);
    assert_eq!(
        load("olmo")?
            .vocab()
            .detokenize(&[6, 11, 12], false, false)?,
        b"a!"
    );
    let m = load("raon")?;
    let ids = m.vocab().tokenize("e\u{301}", false)?;
    assert_eq!(ids, [9, 10]);
    assert_eq!(m.vocab().detokenize(&ids, false, false)?, "é".as_bytes());
    Ok(())
}
