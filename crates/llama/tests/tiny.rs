use ggml::Type;
use ggml_cpu::quant::{decode_row, encode_row};
use std::io::Result;
use vexa_llama_rs::TinyModel;
const MODEL: &[u8] = include_bytes!("../../../tests/fixtures/tiny.gguf");
const GOLD: &[u8] = include_bytes!("../../../tests/fixtures/tiny-logits.bin");
const IDS: [usize; 16] = [
    50, 96, 44, 36, 25, 101, 36, 50, 38, 55, 9, 36, 38, 55, 9, 76,
];
#[test]
fn golden_generation() -> Result<()> {
    let cpu = TinyModel::parse(MODEL, 1)?;
    let parallel = TinyModel::parse(MODEL, 3)?;
    let mut ids = vec![1];
    let (mut error, mut flash_error) = (0f32, 0f32);
    assert_eq!(GOLD.len(), 16 * 128 * 4);
    for (step, reference) in GOLD.chunks_exact(512).enumerate() {
        let slow = cpu.logits(&ids, false)?;
        let flash = parallel.logits(&ids, true)?;
        assert_eq!(slow.len(), 128);
        assert_eq!(flash.len(), 128);
        for ((&a, &b), target) in slow.iter().zip(&flash).zip(reference.chunks_exact(4)) {
            let expected = f32::from_le_bytes(target.try_into().unwrap());
            error = error.max((a - expected).abs());
            flash_error = flash_error.max((a - b).abs())
        }
        ids.push(IDS[step])
    }
    println!("max abs error {error}, attention difference {flash_error}");
    assert!(error < 1e-4);
    assert!(flash_error < 1e-3);
    assert_eq!(cpu.greedy(&[1], 16, false)?, IDS);
    assert_eq!(parallel.greedy(&[1], 16, true)?, IDS);
    Ok(())
}
#[test]
fn quantized_generation() -> Result<()> {
    let mut file = gguf::Model::parse(MODEL)?;
    let blocks = file
        .tensors
        .iter()
        .map(|t| {
            if t.dims.len() == 2 {
                encode_row(Type::Q8_0, &decode_row(Type::F32, t.data)?)
            } else {
                Ok(t.data.to_vec())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    for (t, b) in file.tensors.iter_mut().zip(&blocks) {
        if t.dims.len() == 2 {
            t.dtype = Type::Q8_0 as u32
        }
        t.data = b
    }
    let bytes = file.encode()?;
    check_public_model(&bytes)?;
    let model = TinyModel::parse(&bytes, 2)?;
    assert_eq!(model.greedy(&[1], 16, false)?, IDS);
    Ok(())
}
#[test]
fn invalid_inputs() -> Result<()> {
    let m = TinyModel::parse(MODEL, 1)?;
    assert!(m.logits(&[], true).is_err());
    assert!(m.logits(&[128], false).is_err());
    assert!(m.greedy(&[1], 65, true).is_err());
    assert!(TinyModel::parse(&MODEL[..MODEL.len() - 1], 1).is_err());
    Ok(())
}
#[test]
fn incremental_reference() -> Result<()> {
    let model = vexa_llama_rs::Model::load_from_reader(MODEL, Default::default())?;
    for flash in [false, true] {
        let mut s = model.session(flash)?;
        for (id, reference) in std::iter::once(1).chain(IDS).zip(GOLD.chunks_exact(512)) {
            let out = s.decode(id)?;
            assert_eq!(out.len(), 128);
            for (v, b) in out.iter().zip(reference.chunks_exact(4)) {
                assert!((v - f32::from_le_bytes(b.try_into().unwrap())).abs() < 1e-4);
            }
        }
        assert_eq!(model.greedy(&[1], 16, flash)?, IDS);
        s.truncate(1);
        assert!(s.extend(&[2, 128]).is_err());
        assert_eq!(s.len(), 1);
        assert_eq!(s.decode(4)?, model.logits(&[1, 4], flash)?);
        s.truncate(0);
        assert!(s.is_empty());
        s.extend(&[2; 64])?;
        assert!(s.decode(1).is_err());
        assert_eq!(s.len(), 64);
    }
    Ok(())
}
#[test]
fn adapter_matches_merged_projection() -> Result<()> {
    use gguf::Tensor;
    use vexa_llama_rs::Model;
    let mut f = gguf::Model::parse(MODEL)?;
    let a: Vec<_> = (0..32)
        .flat_map(|i| if i == 5 { 1f32 } else { 0. }.to_le_bytes())
        .collect();
    let b: Vec<_> = (0..128)
        .flat_map(|i| if i == 11 { 0.5f32 } else { 0. }.to_le_bytes())
        .collect();
    f.tensors.push(Tensor {
        name: "output.weight.lora_a",
        dims: vec![32, 1],
        data: &a,
        dtype: 0,
    });
    let load = |file: &gguf::Model<'_>| {
        Model::load_from_reader(file.encode()?.as_slice(), Default::default())
    };
    assert!(load(&f).is_err());
    f.tensors.push(Tensor {
        name: "output.weight.lora_b",
        dims: vec![1, 128],
        data: &b,
        dtype: 0,
    });
    let adapted = load(&f)?.logits(&[1, 3], false)?;
    f.tensors.truncate(f.tensors.len() - 2);
    let original = load(&f)?.logits(&[1, 3], false)?;
    assert_ne!(adapted[11], original[11]);
    let t = f
        .tensors
        .iter_mut()
        .find(|t| t.name == "output.weight")
        .unwrap();
    let mut data = t.data.to_vec();
    let idx = 4 * (11 * 32 + 5);
    let elem = &mut data[idx..idx + 4];
    let merged = f32::from_le_bytes(elem[..].try_into().unwrap()) + 0.5;
    elem.copy_from_slice(&merged.to_le_bytes());
    t.data = &data;
    let reference = load(&f)?.logits(&[1, 3], false)?;
    for (x, y) in adapted.iter().zip(reference) {
        assert!((x - y).abs() < 1e-5)
    }
    Ok(())
}

fn check_public_model(bytes: &[u8]) -> Result<()> {
    let m = vexa_llama_rs::Model::load_from_reader(bytes, Default::default())?;
    let mut c = vexa_llama_rs::Context::new(&m, Default::default())?;
    let mut id = 1;
    for want in IDS {
        c.process(&vexa_llama_rs::BatchExt::prompt(&[id], 0))?;
        id = c.greedy(0).unwrap();
        assert_eq!(id, want);
    }
    assert_eq!(m.greedy(&[1], 16, true)?, IDS);
    let mut be = gguf::Model::parse(bytes)?;
    let data: Vec<_> = be
        .tensors
        .iter()
        .map(|t| {
            let mut v = t.data.to_vec();
            if t.dtype == Type::Q8_0 as u32 {
                for block in v.chunks_exact_mut(34) {
                    block[..2].reverse()
                }
            } else {
                assert_eq!(t.dtype, Type::F32 as u32);
                for word in v.chunks_exact_mut(4) {
                    word.reverse()
                }
            }
            v
        })
        .collect();
    be.big_endian = true;
    for (t, v) in be.tensors.iter_mut().zip(&data) {
        t.data = v
    }
    let saved = be.encode()?;
    let m2 = vexa_llama_rs::Model::load_from_reader(saved.as_slice(), Default::default())?;
    assert_eq!(
        m.logits(&[1, 50, 96], false)?,
        m2.logits(&[1, 50, 96], false)?
    );
    assert_eq!(m2.greedy(&[1], 16, false)?, IDS);
    let mut out = vec![];
    m2.save(&mut out)?;
    assert_eq!(saved, out);
    Ok(())
}
#[test]
fn public_f32_endian_generation() -> Result<()> {
    check_public_model(MODEL)
}
