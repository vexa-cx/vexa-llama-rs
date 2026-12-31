use vexa_llama_rs::{Model, ModelParams, VocabType};
fn check(name: &str, kind: VocabType) -> std::io::Result<()> {
    let path = format!("../../tests/fixtures/ggml-vocab-{name}.gguf");
    let model = Model::load(
        &path,
        ModelParams {
            vocab_only: true,
            ..Default::default()
        },
    )?;
    let v = model.vocab();
    assert_eq!(v.kind(), kind);
    let input = std::fs::read_to_string(format!("{path}.inp"))?;
    let expected = std::fs::read_to_string(format!("{path}.out"))?;
    let cases: Vec<_> = input.split_terminator("\n__ggml_vocab_test__\n").collect();
    assert_eq!(cases.len(), expected.lines().count());
    assert_eq!(cases.len(), if name == "qwen35" { 50 } else { 46 });
    for (i, (text, line)) in cases.into_iter().zip(expected.lines()).enumerate() {
        let ids: Vec<usize> = line
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let got = v.tokenize(text, false)?;
        assert_eq!(got, ids, "{name} case {i} {text:?}")
    }
    Ok(())
}
#[test]
fn bert() -> std::io::Result<()> {
    check("bert-bge", VocabType::Wpm)
}
#[test]
fn spm() -> std::io::Result<()> {
    check("llama-spm", VocabType::Spm)
}
#[test]
fn gpt2() -> std::io::Result<()> {
    check("gpt-2", VocabType::Bpe)
}
#[test]
fn llama_bpe() -> std::io::Result<()> {
    check("llama-bpe", VocabType::Bpe)
}
#[test]
fn qwen2() -> std::io::Result<()> {
    check("qwen2", VocabType::Bpe)
}
#[test]
fn qwen35() -> std::io::Result<()> {
    check("qwen35", VocabType::Bpe)
}
#[test]
fn mpt() -> std::io::Result<()> {
    check("mpt", VocabType::Bpe)
}
#[test]
fn phi_3() -> std::io::Result<()> {
    check("phi-3", VocabType::Spm)
}
#[test]
fn refact() -> std::io::Result<()> {
    check("refact", VocabType::Bpe)
}
#[test]
fn starcoder() -> std::io::Result<()> {
    check("starcoder", VocabType::Bpe)
}
#[test]
fn command_r() -> std::io::Result<()> {
    check("command-r", VocabType::Bpe)
}
#[test]
fn falcon() -> std::io::Result<()> {
    check("falcon", VocabType::Bpe)
}
#[test]
fn deepseek_coder() -> std::io::Result<()> {
    check("deepseek-coder", VocabType::Bpe)
}
#[test]
fn deepseek_llm() -> std::io::Result<()> {
    check("deepseek-llm", VocabType::Bpe)
}
#[test]
fn gemma_4() -> std::io::Result<()> {
    check("gemma-4", VocabType::Bpe)
}

#[test]
fn decode_bytes() -> std::io::Result<()> {
    for name in ["llama-spm", "gpt-2"] {
        let model = Model::load(
            format!("../../tests/fixtures/ggml-vocab-{name}.gguf"),
            ModelParams {
                vocab_only: true,
                ..Default::default()
            },
        )?;
        let v = model.vocab();
        for text in ["", "  Zürich\n🌱 水", "abc\t\0 xyz"] {
            let ids = v.tokenize(text, false)?;
            assert_eq!(v.detokenize(&ids, false, false)?, text.as_bytes(), "{name}");
        }
        assert!(v.token_to_piece(usize::MAX, false).is_err());
        if name == "llama-spm" {
            assert_eq!(v.tokenize_with_special("<s>", false, true)?, [1]);
            assert_eq!(v.token_to_piece(1, true)?, b"<s>");
            assert!(v.token_to_piece(1, false)?.is_empty());
        }
    }
    Ok(())
}
