use std::io::Result;
use vexa_llama_rs::{BatchExt, BatchRow, Context, ContextParams, Input, Model, Pooling};
fn model() -> Result<Model> {
    Model::load_from_reader(
        &include_bytes!("../../../tests/fixtures/tiny.gguf")[..],
        Default::default(),
    )
}
fn context(m: &Model, pooling: Pooling) -> Result<Context<'_>> {
    Context::new(
        m,
        ContextParams {
            n_seq_max: 3,
            n_ubatch: 1,
            embeddings: true,
            pooling,
            ..Default::default()
        },
    )
}
#[test]
fn routed_rows_and_pooling() -> Result<()> {
    let m = model()?;
    for pool in [Pooling::Mean, Pooling::Cls, Pooling::Last, Pooling::None] {
        let mut c = context(&m, pool)?;
        let mut b = BatchExt::prompt(&[1], 0);
        b.rows[0].sequences.push(1);
        b.push(5, 1, true);
        b.push(3, 0, true);
        c.process(&b)?;
        assert_eq!(c.n_outputs(), 4);
        assert_eq!(c.output_seq(2), Some(1));
        assert_eq!(c.logits(2).unwrap(), m.logits(&[1, 5], false)?);
        assert_eq!(c.logits(3).unwrap(), m.logits(&[1, 3], false)?);
        let a = c.embedding(0).unwrap();
        let z = c.embedding(3).unwrap();
        assert_eq!(z.len(), 32);
        let v = c.embedding_seq(0);
        match pool {
            Pooling::Mean => {
                for ((x, y), t) in a.iter().zip(z).zip(v.unwrap()) {
                    assert_eq!((x + y) / 2., *t)
                }
            }
            Pooling::Cls => assert_eq!(v, Some(a)),
            Pooling::Last => assert_eq!(v, Some(z)),
            Pooling::Rank => unreachable!(),
            Pooling::None => assert!(v.is_none()),
        }
    }
    Ok(())
}
#[test]
fn replay_edit_and_restore() -> Result<()> {
    let m = model()?;
    let mut c = context(&m, Pooling::None)?;
    c.process(&BatchExt::prompt(&[1, 2, 3], 0))?;
    c.seq_cp(0, 1, 1..3)?;
    assert_eq!(c.pos_min(1), Some(1));
    c.seq_add(1, 0..3, -1)?;
    assert_eq!(c.pos_max(1), Some(1));
    let state = c.state_get()?;
    let single = c.state_seq_get(1)?;
    assert_eq!(&state[..4], b"GGSN");
    assert_eq!(&single[..4], b"GGSQ");
    c.seq_rm(0, 1..3)?;
    c.seq_keep(0)?;
    assert_eq!(c.pos_max(0), Some(0));
    assert_eq!(c.pos_max(1), None);
    c.state_set(&state)?;
    c.state_seq_set(2, &single)?;
    let before = c.state_get()?;
    for cut in [0, 4, state.len() - 1] {
        assert!(c.state_set(&state[..cut]).is_err());
        assert_eq!(before, c.state_get()?);
    }
    c.decode(&BatchExt::prompt(&[4], 2))?;
    assert_eq!(c.logits(0).unwrap(), m.logits(&[2, 3, 4], false)?);
    c.seq_div(2, 0..3, 2)?;
    assert_eq!(c.pos_max(2), Some(1));
    assert!(c.seq_div(0, 0..3, 0).is_err());
    c.clear();
    assert!(c.pos_min(0).is_none());
    Ok(())
}
#[test]
fn rollback_and_input_embeddings() -> Result<()> {
    let m = model()?;
    let mut c = context(&m, Pooling::None)?;
    let gg = m.gguf()?;
    let table = gg
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    let v = table.data[128..256]
        .chunks_exact(4)
        .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
        .collect();
    c.process(&BatchExt {
        rows: vec![BatchRow {
            input: Input::Embedding(v),
            sequences: vec![0],
            position: Some(0),
            output: true,
        }],
    })?;
    assert_eq!(c.logits(0).unwrap(), m.logits(&[1], false)?);
    let before = c.state_get()?;
    assert!(c.process(&BatchExt::prompt(&[2, 129], 0)).is_err());
    assert_eq!(before, c.state_get()?);
    let counter = std::sync::atomic::AtomicUsize::new(0);
    c.set_abort_callback(move || counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1);
    assert!(c.process(&BatchExt::prompt(&[3, 4], 0)).is_err());
    assert_eq!(before, c.state_get()?);
    assert_eq!(c.greedy(0), Some(50));
    c.clear();
    c.state_set(&before)?;
    assert_eq!(before, c.state_get()?);
    Ok(())
}
#[test]
#[allow(deprecated)]
fn legacy() -> Result<()> {
    let m = model()?;
    let mut c = context(&m, Pooling::None)?;
    c.decode_batch(vexa_llama_rs::Batch {
        tokens: &[1],
        sequence: 0,
    })?;
    assert_eq!(c.greedy(0), Some(50));
    Ok(())
}
#[test]
fn state_files_and_wrong_model() -> Result<()> {
    let model = model()?;
    let mut c = context(&model, Pooling::None)?;
    c.process(&BatchExt::prompt(&[1, 50], 0))?;
    let dir = std::env::temp_dir().join(format!(
        "llama-context-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let full = dir.join("context.ggsn");
    let one = dir.join("sequence.ggsq");
    c.state_save(&full)?;
    c.state_seq_save(0, &one)?;
    let mut recovered = context(&model, Pooling::None)?;
    recovered.state_load(&full)?;
    recovered.state_seq_load(1, &one)?;
    let mut batch = BatchExt::prompt(&[96], 0);
    batch.rows[0].sequences.push(1);
    recovered.process(&batch)?;
    assert_eq!(recovered.greedy(0), Some(44));
    assert_eq!(recovered.logits(0), recovered.logits(1));
    let mut other = std::fs::read(&full)?;
    other[12] ^= 1;
    assert!(recovered.state_set(&other).is_err());
    assert_eq!(recovered.pos_max(1), Some(2));
    assert!(recovered.state_seq_load(0, &full).is_err());
    assert!(recovered.state_load(&one).is_err());
    std::fs::remove_file(full)?;
    std::fs::remove_file(one)?;
    std::fs::remove_dir(dir)?;
    Ok(())
}
