use vexa_gguf::{Model, Tensor, Value::*, snapshot};
#[test]
fn upstream_vocab() {
    let bytes = snapshot("../../tests/fixtures/ggml-vocab-bert-bge.gguf").unwrap();
    let m = Model::parse(&bytes).unwrap();
    assert!(
        m.metadata
            .iter()
            .any(|(k, _)| *k == "tokenizer.ggml.tokens")
    );
    let encoded = m.encode().unwrap();
    assert_eq!(encoded.len(), bytes.len());
    assert!(encoded == bytes[..]);
}
fn sample() -> Model<'static> {
    Model {
        metadata: vec![
            ("general.alignment", U32(64)),
            ("a", U8(1)),
            ("b", I8(-1)),
            ("c", U16(300)),
            ("d", I16(-3)),
            ("e", I32(-4)),
            ("f", F32(0.1)),
            ("g", Bool(true)),
            ("h", Bytes(b"a\xff")),
            ("i", Array(8, vec![Bytes(b""), Bytes(b"ab")])),
            ("j", U64(u64::MAX)),
            ("k", I64(-8)),
            ("l", F64(2.5)),
        ],
        tensors: vec![
            Tensor {
                name: "x",
                dims: vec![2, 2],
                dtype: 0,
                data: &[1; 16],
            },
            Tensor {
                name: "y",
                dims: vec![32],
                dtype: 2,
                data: &[2; 18],
            },
        ],
        ..Model::default()
    }
}
#[test]
fn roundtrip() {
    for version in [2, 3] {
        for big_endian in [false, true] {
            let m = Model {
                version,
                big_endian,
                ..sample()
            };
            let bytes = m.encode().unwrap();
            assert_eq!(
                &bytes[4..8],
                if big_endian {
                    version.to_be_bytes()
                } else {
                    version.to_le_bytes()
                }
            );
            assert_eq!(Model::parse(&bytes).unwrap(), m);
        }
    }
}
#[test]
fn truncated_and_bad_magic() {
    let mut bytes = sample().encode().unwrap();
    for i in 0..bytes.len() {
        assert!(Model::parse(&bytes[..i]).is_err())
    }
    bytes[0] = 0;
    assert!(Model::parse(&bytes).is_err())
}
#[test]
fn invalid_layout() {
    let mut m = sample();
    m.tensors[1].dims[0] = 31;
    assert!(m.encode().is_err());
    let mut m = sample();
    m.metadata[0].1 = U32(3);
    assert!(m.encode().is_err());
    let mut m = sample();
    m.metadata.push(("a", Bool(false)));
    assert!(m.encode().is_err());
    let mut m = sample();
    m.metadata.push(("arr", Array(0, vec![I8(0)])));
    assert!(m.encode().is_err());
}
