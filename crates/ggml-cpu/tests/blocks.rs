use vexa_ggml_cpu::quant::*;
#[test]
fn upstream_blocks() {
    let mut reference = &include_bytes!("../../../tests/fixtures/blocks.bin")[..];
    let mut decoded = &include_bytes!("../../../tests/fixtures/decoded.bin")[..];
    for j in 0..16 {
        let x: [f32; 256] = std::array::from_fn(|i| match j {
            0 => 0.,
            1 => -2.25,
            _ => (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.,
        });
        macro_rules! verify {
            ($encoder:ident,$decoder:ident,$n:literal,$limit:literal) => {{
                let data = $encoder(x[..$n].try_into().unwrap());
                let (expected, rest) = reference.split_at(data.len());
                assert_eq!(
                    data.as_slice(),
                    expected,
                    "{} case {j}",
                    stringify!($encoder)
                );
                reference = rest;
                let restored = $decoder(&data);
                if stringify!($encoder) != "q8_1" {
                    for v in restored {
                        let (next, tail) = decoded.split_at(4);
                        assert_eq!(v.to_le_bytes(), next, "{} case {j}", stringify!($decoder));
                        decoded = tail;
                    }
                }
                for (v, w) in restored.iter().zip(x) {
                    assert!(
                        (v - w).abs() <= $limit,
                        "{} case {j}: {v} vs {w}",
                        stringify!($encoder)
                    )
                }
            }};
        }
        verify!(q4_0, unpack_q4_0, 32, 0.9);
        verify!(q4_1, unpack_q4_1, 32, 0.5);
        verify!(q5_0, unpack_q5_0, 32, 0.45);
        verify!(q5_1, unpack_q5_1, 32, 0.25);
        verify!(q8_0, unpack_q8_0, 32, 0.04);
        verify!(q8_1, unpack_q8_1, 32, 0.04);
        verify!(q1_0, unpack_q1_0, 128, 7.);
        verify!(q2_0, unpack_q2_0, 64, 3.5);
        verify!(q8_k, unpack_q8_k, 256, 0.04);
        verify!(tq1_0, unpack_tq1_0, 256, 3.5);
        verify!(tq2_0, unpack_tq2_0, 256, 3.5);
        verify!(ptq1_0, unpack_ptq1_0, 128, 3.5);
        verify!(mxfp4, unpack_mxfp4, 32, 1.1);
        verify!(nvfp4, unpack_nvfp4, 64, 1.3);
    }
    assert!(reference.is_empty());
    assert!(decoded.is_empty());
}
#[test]
fn dot_products() {
    let x = std::array::from_fn(|i| (i as f32).sin());
    let y = std::array::from_fn(|i| 127. - i as f32 * 6.);
    let expected = |a: [f32; 32]| a.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    let b = q8_1(&y);
    assert_eq!(dot_q4_1(&q4_1(&x), &b), expected(unpack_q4_1(&q4_1(&x))));
    assert_eq!(dot_q5_1(&q5_1(&x), &b), expected(unpack_q5_1(&q5_1(&x))));
    assert_eq!(
        dot_q5_0(&q5_0(&x), &q8_0(&y)),
        expected(unpack_q5_0(&q5_0(&x)))
    );
}
#[test]
fn float_codes() {
    for b in 0..=u8::MAX {
        let v = unpack_f8_e4m3(b);
        if b & 127 == 127 {
            assert!(v.is_nan());
            assert_eq!(f8_e4m3(v), 127)
        } else {
            assert_eq!(f8_e4m3(v), b)
        }
    }
    assert_eq!(f8_e4m3(-f32::INFINITY), 254);
    assert_eq!(f8_e4m3(1.0625), 56);
    assert_eq!(f8_e4m3(1.1875), 58);
    assert_eq!(f8_e4m3(7.5 / 512.), 8);
    for b in 0..=u16::MAX {
        let v = unpack_bf16(b);
        assert_eq!(bf16(v), if v.is_nan() { b | 64 } else { b })
    }
    assert_eq!(bf16(f32::from_bits(0x3f808000)), 0x3f80);
    assert_eq!(bf16(f32::from_bits(0x3f818000)), 0x3f82);
}
#[test]
fn k_decoders() {
    let mut data = &include_bytes!("../../../tests/fixtures/k.bin")[..];
    for j in 0..16 {
        macro_rules! check {
            ($decode:ident,$size:literal) => {{
                let (block, tail) = data.split_at($size);
                let got = $decode(block.try_into().unwrap());
                let (expected, tail) = tail.split_at(1024);
                for (i, (v, bytes)) in got.iter().zip(expected.chunks_exact(4)).enumerate() {
                    assert_eq!(
                        v.to_le_bytes(),
                        bytes,
                        "{} case {j} element {i}",
                        stringify!($decode)
                    );
                }
                data = tail;
            }};
        }
        check!(unpack_q2_k, 84);
        check!(unpack_q3_k, 110);
        check!(unpack_q4_k, 144);
        check!(unpack_q5_k, 176);
        check!(unpack_q6_k, 210);
    }
    assert!(data.is_empty())
}
#[test]
fn k_encoders() {
    verify_k(include_bytes!("../../../tests/fixtures/k.bin"), false);
}
#[test]
fn k_uneven_groups() {
    verify_k(include_bytes!("../../../tests/fixtures/k-edge.bin"), true);
}
fn verify_k(mut data: &[u8], uneven: bool) {
    for j in 0..16 {
        let x: [f32; 256] = std::array::from_fn(|i| {
            if uneven {
                let v = (((i * 43 + j * 107 + i * j * 29) % 401) as f32 - 200.) / 61.;
                match i / 16 % 5 {
                    0 => 0.,
                    1 => v * 1e-8,
                    2 => v.abs(),
                    3 => -(j as f32) * 0.25,
                    _ => v * 32.,
                }
            } else {
                match j {
                    0 => 0.,
                    1 => -2.25,
                    _ => (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.,
                }
            }
        });
        macro_rules! check {
            ($enc:ident,$dec:ident) => {{
                let got = $enc(&x);
                let (expected, rest) = data.split_at(got.len());
                for (i, (a, b)) in got.iter().zip(expected).enumerate() {
                    assert_eq!(a, b, "{} case {j} byte {i}", stringify!($enc))
                }
                for (i, (v, bytes)) in $dec(&got)
                    .iter()
                    .zip(rest[..1024].chunks_exact(4))
                    .enumerate()
                {
                    assert_eq!(
                        v.to_le_bytes(),
                        bytes,
                        "{} case {j} element {i}",
                        stringify!($dec)
                    )
                }
                data = &rest[1024..];
            }};
        }
        check!(q2_k, unpack_q2_k);
        check!(q3_k, unpack_q3_k);
        check!(q4_k, unpack_q4_k);
        check!(q5_k, unpack_q5_k);
        check!(q6_k, unpack_q6_k);
    }
    assert!(data.is_empty())
}
#[test]
fn iq4_reference() {
    let mut data = &include_bytes!("../../../tests/fixtures/iq4.bin")[..];
    for j in 1..16 {
        let x: [f32; 256] = std::array::from_fn(|i| {
            if j == 1 {
                -2.25
            } else {
                (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.
            }
        });
        macro_rules! check {
            ($enc:ident,$dec:ident,$n:literal) => {{
                let got = $enc(x[..$n].try_into().unwrap());
                let (expected, rest) = data.split_at(got.len());
                assert_eq!(got.as_slice(), expected, "{} case {j}", stringify!($enc));
                let (ys, rest) = rest.split_at(4 * $n);
                for (v, w) in $dec(&got).iter().zip(ys.chunks_exact(4)) {
                    assert_eq!(v.to_le_bytes(), w)
                }
                data = rest;
            }};
        }
        check!(iq4_nl, unpack_iq4_nl, 32);
        check!(iq4_xs, unpack_iq4_xs, 256);
    }
    assert!(data.is_empty());
    assert!(unpack_iq4_nl(&iq4_nl(&[0.; 32])).iter().all(|v| *v == 0.));
}
#[test]
fn lattice_decoders() {
    let mut data = &include_bytes!("../../../tests/fixtures/lattice.bin")[..];
    for j in 0..16 {
        macro_rules! check {
            ($decode:ident,$size:literal) => {{
                let (block, tail) = data.split_at($size);
                let got = $decode(block.try_into().unwrap());
                let (expected, tail) = tail.split_at(1024);
                for (i, (v, bytes)) in got.iter().zip(expected.chunks_exact(4)).enumerate() {
                    assert_eq!(
                        v.to_le_bytes(),
                        bytes,
                        "{} case {j} element {i}",
                        stringify!($decode)
                    );
                }
                data = tail;
            }};
        }
        check!(unpack_iq2_xxs, 66);
        check!(unpack_iq2_xs, 74);
        check!(unpack_iq2_s, 82);
        check!(unpack_iq3_xxs, 98);
        check!(unpack_iq3_s, 110);
        check!(unpack_iq1_s, 50);
        check!(unpack_iq1_m, 56);
    }
    assert!(data.is_empty())
}
#[test]
fn row_formats() {
    use ggml::Type;
    use ggml::Type::*;
    let mut formats = 0;
    let mut lattice = &include_bytes!("../../../tests/fixtures/lattice.bin")[..];
    for id in [16, 17, 22, 18, 21, 19, 29]
        .into_iter()
        .chain((0..=143).filter(|v| !matches!(v, 16 | 17 | 22 | 18 | 21 | 19 | 29)))
    {
        let Ok(ty) = Type::try_from(id) else { continue };
        let (n, b) = ty.layout();
        let (n, b) = (n as usize, b as usize);
        let x: Vec<_> = (0..2 * n).map(|i| (i % 11) as f32 - 5.).collect();
        let (bytes, expected) = match ty {
            IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S | IQ1_M => {
                assert_eq!(encode_row(ty, &x).unwrap().len(), 2 * b);
                let (block, tail) = lattice.split_at(b);
                let (reference, tail) = tail.split_at(1024);
                lattice = tail;
                let decoded: Vec<_> = reference
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                (block.repeat(2), decoded.repeat(2))
            }
            _ => {
                let bytes = encode_row(ty, &x).unwrap();
                assert_eq!(bytes.len(), 2 * b);
                let decoded = decode_row(ty, &bytes).unwrap();
                if n == 1 {
                    assert_eq!(decoded, x)
                } else {
                    assert_eq!(encode_row(ty, &x[n..]).unwrap(), bytes[b..]);
                    assert!(encode_row(ty, &x[1..]).is_err())
                }
                (bytes, decoded)
            }
        };
        assert_eq!(expected.len(), 2 * n);
        let reference = expected
            .iter()
            .zip(&x)
            .map(|(a, b)| f64::from(a * b))
            .sum::<f64>() as f32;
        assert_eq!(dot_row(ty, &bytes, &x).unwrap(), reference, "{ty:?}");
        assert!(dot_row(ty, &bytes, &x[1..]).is_err());
        if b > 1 {
            assert!(decode_row(ty, &bytes[1..]).is_err())
        }
        formats += 1;
    }
    assert_eq!(formats, 37);
}
#[test]
fn iq_encoding() {
    use ggml::Type::*;
    let mut data = &include_bytes!("../../../tests/fixtures/iq-encode.bin")[..];
    let mut failures = vec![];
    for j in 0..16 {
        let x: [f32; 256] = std::array::from_fn(|i| match j {
            0 => 0.,
            1 => -2.25,
            _ => (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.,
        });
        for ty in [IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS] {
            let got = encode_row(ty, &x).unwrap();
            let (expected, rest) = data.split_at(ty.layout().1 as usize);
            data = rest;
            if let Some(i) = expected.iter().zip(&got).position(|(a, b)| a != b) {
                failures.push((ty, j, i, expected[i], got[i]))
            }
        }
    }
    assert!(data.is_empty());
    assert!(failures.is_empty(), "{failures:?}")
}
#[test]
fn iq1_encoding() {
    use ggml::Type::*;
    let mut data = &include_bytes!("../../../tests/fixtures/iq1-encode.bin")[..];
    for j in 0..16 {
        let x: [f32; 256] = std::array::from_fn(|i| match j {
            0 => 0.,
            1 => -2.25,
            _ => (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.,
        });
        for ty in [IQ1_S, IQ1_M] {
            let got = encode_row(ty, &x).unwrap();
            let (expected, rest) = data.split_at(ty.layout().1 as usize);
            data = rest;
            assert_eq!(got, expected, "{ty:?} case {j}")
        }
    }
    assert!(data.is_empty())
}
#[test]
fn weighted_iq() {
    use ggml::Type::*;
    let mut data = &include_bytes!("../../../tests/fixtures/iq-weighted.bin")[..];
    let weights = std::array::from_fn(|i| 0.25 + (i % 13) as f32 * 0.125);
    for j in 0..16 {
        let x: [f32; 256] = std::array::from_fn(|i| match j {
            0 => 0.,
            1 => -2.25,
            _ => (((i * 73 + j * 89 + i * j * 17) % 509) as f32 - 254.) / 37.,
        });
        for ty in [IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M] {
            let got = encode_iq(ty, &x, Some(&weights)).unwrap();
            let (expected, rest) = data.split_at(ty.layout().1 as usize);
            data = rest;
            assert_eq!(got, expected, "{ty:?} case {j}")
        }
    }
    assert!(data.is_empty());
    assert!(encode_iq(IQ1_M, &[1.; 256], Some(&[-1.; 256])).is_err());
    assert!(encode_iq(IQ3_S, &[f32::NAN; 256], None).is_err());
}
// mirrors: tests/test-quantize-fns.cpp::generate_data and dot_product_error
#[test]
fn upstream_cosine_rows() {
    use ggml::Type::{self, *};
    let generate = |offset: f32| {
        (0..4096)
            .map(|i| (0.1 + f64::from(2. * (i as f32 + offset).cos())) as f32)
            .collect::<Vec<_>>()
    };
    let x = generate(0.);
    let y = generate(1.);
    let product = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>();
    let original = product(&x, &y);
    let mut count = 0;
    for ty in (0..=143).filter_map(|i| Type::try_from(i).ok()) {
        let lhs = encode_row(ty, &x).unwrap();
        let rhs = encode_row(dot_type(ty), &y).unwrap();
        let a = decode_row(ty, &lhs).unwrap();
        let b = decode_row(dot_type(ty), &rhs).unwrap();
        let got = vec_dot(ty, &lhs, &rhs).unwrap();
        let diff = (got - product(&a, &b)).abs() / 4096.;
        assert!(diff < 0.0001, "{ty:?} scalar difference {diff}");
        let err = (got - original).abs() / 4096.;
        let limit = match ty {
            Q2_K => 0.04,
            // No from_float callback in ggml-cpu.c. Compare the packed
            // cosine data to the upstream quantize_iq* functions directly.
            IQ1_S | IQ1_M | IQ2_XS | IQ2_XXS | IQ3_XXS | IQ3_S | IQ2_S => {
                let order = [IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M];
                let off = order
                    .iter()
                    .take_while(|&&t| t != ty)
                    .map(|t| t.layout().1 as usize)
                    .sum::<usize>();
                let fixture = include_bytes!("../../../tests/fixtures/iq-cosine.bin");
                for (j, block) in lhs.chunks_exact(ty.layout().1 as usize).enumerate() {
                    let start = j * 536 + off;
                    assert_eq!(
                        block,
                        &fixture[start..start + block.len()],
                        "{ty:?} cosine block {j}"
                    );
                }
                count += 1;
                continue;
            }
            Q1_0 => 0.40,
            TQ1_0 | TQ2_0 | Q2_0 | PTQ1_0 => 0.15,
            NVFP4 => 0.03,
            I8 | I16 | I32 | I64 => {
                count += 1;
                continue;
            }
            _ => 0.02,
        };
        assert!(err < limit, "{ty:?} quantization error {err}");
        count += 1
    }
    assert_eq!(count, 37);
}
