//! Row conversions use the block geometry of ggml.c::type_traits.
use super::*;
use ggml::Type;
use std::io::{Error, ErrorKind, Result};
fn invalid() -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "incomplete block or mismatched row length",
    )
}
fn array<T, const N: usize>(x: &[T]) -> Result<&[T; N]> {
    x.try_into().map_err(|_| invalid())
}
fn capacity<T>(n: usize, width: usize, output: usize) -> Result<Vec<T>> {
    if n % width != 0 {
        return Err(invalid());
    }
    let len = (n / width).checked_mul(output).ok_or_else(invalid)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(Error::other)?;
    Ok(v)
}
/// Encode whole blocks in little-endian order using ggml reference rounding.
/// Integer conversions truncate and saturate. IQ1_S, IQ2_XS and IQ2_XXS use unit importance.
/// ```
/// use vexa_ggml_cpu::quant::{encode_row,decode_row};
/// let bytes=encode_row(ggml::Type::Q4_K,&[0.;256])?;
/// assert_eq!(decode_row(ggml::Type::Q4_K,&bytes)?,vec![0.;256]);
/// # Ok::<(),std::io::Error>(())
/// ```
pub fn encode_row(ty: Type, x: &[f32]) -> Result<Vec<u8>> {
    use Type::*;
    let (n, b) = ty.layout();
    let mut out = capacity(x.len(), n as usize, b as usize)?;
    for block in x.chunks_exact(n as usize) {
        let v = block[0];
        match ty {
            F32 => out.extend(v.to_le_bytes()),
            F64 => out.extend((v as f64).to_le_bytes()),
            I8 => out.push(v as i8 as u8),
            I16 => out.extend((v as i16).to_le_bytes()),
            I32 => out.extend((v as i32).to_le_bytes()),
            I64 => out.extend((v as i64).to_le_bytes()),
            F16 => out.extend(half(v).to_le_bytes()),
            BF16 => out.extend(bf16(v).to_le_bytes()),
            F8_E4M3 => out.push(f8_e4m3(v)),
            Q1_0 => out.extend(q1_0(array(block)?)),
            Q2_0 => out.extend(q2_0(array(block)?)),
            Q4_0 => out.extend(q4_0(array(block)?)),
            Q4_1 => out.extend(q4_1(array(block)?)),
            Q5_0 => out.extend(q5_0(array(block)?)),
            Q5_1 => out.extend(q5_1(array(block)?)),
            Q8_0 => out.extend(q8_0(array(block)?)),
            Q8_1 => out.extend(q8_1(array(block)?)),
            Q2_K => out.extend(q2_k(array(block)?)),
            Q3_K => out.extend(q3_k(array(block)?)),
            Q4_K => out.extend(q4_k(array(block)?)),
            Q5_K => out.extend(q5_k(array(block)?)),
            Q6_K => out.extend(q6_k(array(block)?)),
            Q8_K => out.extend(q8_k(array(block)?)),
            MXFP4 => out.extend(mxfp4(array(block)?)),
            NVFP4 => out.extend(nvfp4(array(block)?)),
            TQ1_0 => out.extend(tq1_0(array(block)?)),
            TQ2_0 => out.extend(tq2_0(array(block)?)),
            PTQ1_0 => out.extend(ptq1_0(array(block)?)),
            IQ4_NL => out.extend(iq4_nl(array(block)?)),
            IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S => {
                out.extend(encode_iq(ty, array(block)?, None)?)
            }
            IQ4_XS => out.extend(iq4_xs(array(block)?)),
        }
    }
    Ok(out)
}
/// Expand complete little-endian ggml blocks to F32. Large integers and F64
/// values are rounded to the closest representable F32.
pub fn decode_row(ty: Type, data: &[u8]) -> Result<Vec<f32>> {
    use Type::*;
    let (n, b) = ty.layout();
    let mut out = capacity(data.len(), b as usize, n as usize)?;
    for block in data.chunks_exact(b as usize) {
        match ty {
            F32 => out.push(f32::from_le_bytes(*array(block)?)),
            F64 => out.push(f64::from_le_bytes(*array(block)?) as f32),
            I8 => out.push(block[0] as i8 as f32),
            I16 => out.push(i16::from_le_bytes(*array(block)?) as f32),
            I32 => out.push(i32::from_le_bytes(*array(block)?) as f32),
            I64 => out.push(i64::from_le_bytes(*array(block)?) as f32),
            F16 => out.push(float(u16::from_le_bytes(*array(block)?))),
            BF16 => out.push(unpack_bf16(u16::from_le_bytes(*array(block)?))),
            F8_E4M3 => out.push(unpack_f8_e4m3(block[0])),
            Q1_0 => out.extend(unpack_q1_0(array(block)?)),
            Q2_0 => out.extend(unpack_q2_0(array(block)?)),
            Q4_0 => out.extend(unpack_q4_0(array(block)?)),
            Q4_1 => out.extend(unpack_q4_1(array(block)?)),
            Q5_0 => out.extend(unpack_q5_0(array(block)?)),
            Q5_1 => out.extend(unpack_q5_1(array(block)?)),
            Q8_0 => out.extend(unpack_q8_0(array(block)?)),
            Q8_1 => out.extend(unpack_q8_1(array(block)?)),
            Q2_K => out.extend(unpack_q2_k(array(block)?)),
            Q3_K => out.extend(unpack_q3_k(array(block)?)),
            Q4_K => out.extend(unpack_q4_k(array(block)?)),
            Q5_K => out.extend(unpack_q5_k(array(block)?)),
            Q6_K => out.extend(unpack_q6_k(array(block)?)),
            Q8_K => out.extend(unpack_q8_k(array(block)?)),
            MXFP4 => out.extend(unpack_mxfp4(array(block)?)),
            NVFP4 => out.extend(unpack_nvfp4(array(block)?)),
            TQ1_0 => out.extend(unpack_tq1_0(array(block)?)),
            TQ2_0 => out.extend(unpack_tq2_0(array(block)?)),
            PTQ1_0 => out.extend(unpack_ptq1_0(array(block)?)),
            IQ4_NL => out.extend(unpack_iq4_nl(array(block)?)),
            IQ4_XS => out.extend(unpack_iq4_xs(array(block)?)),
            IQ1_M => out.extend(unpack_iq1_m(array(block)?)),
            IQ1_S => out.extend(unpack_iq1_s(array(block)?)),
            IQ2_XXS => out.extend(unpack_iq2_xxs(array(block)?)),
            IQ2_XS => out.extend(unpack_iq2_xs(array(block)?)),
            IQ2_S => out.extend(unpack_iq2_s(array(block)?)),
            IQ3_XXS => out.extend(unpack_iq3_xxs(array(block)?)),
            IQ3_S => out.extend(unpack_iq3_s(array(block)?)),
        }
    }
    Ok(out)
}
// mirrors: ggml/src/ggml-cpu/vec.cpp::ggml_vec_dot_f32 (scalar path)
/// Dot an encoded row with F32 input using F32 products and an F64 sum.
/// This reference path expands the encoded row into a temporary buffer.
pub fn dot_row(ty: Type, data: &[u8], rhs: &[f32]) -> Result<f32> {
    let (n, b) = ty.layout();
    if rhs.len() % n as usize != 0
        || (rhs.len() / n as usize).checked_mul(b as usize) != Some(data.len())
    {
        return Err(invalid());
    }
    Ok(decode_row(ty, data)?
        .into_iter()
        .zip(rhs)
        .map(|(x, y)| f64::from(x * y))
        .sum::<f64>() as f32)
}
// mirrors: ggml/src/ggml-cpu/ggml-cpu.c::type_traits_cpu
/// Right-hand storage for [vec_dot]. Types without a CPU pairing use F32.
pub fn dot_type(ty: Type) -> Type {
    use Type::*;
    match ty {
        Q1_0 | Q2_0 | Q4_0 | Q5_0 | Q8_0 | MXFP4 | NVFP4 | IQ4_NL | PTQ1_0 => Q8_0,
        Q4_1 | Q5_1 | Q8_1 => Q8_1,
        Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS
        | IQ3_S | IQ4_XS | TQ1_0 | TQ2_0 => Q8_K,
        BF16 => BF16,
        _ => F32,
    }
}
/// Compute one scalar ggml vec_dot with the right row encoded as [dot_type].
/// Q4 and Q5 legacy pairs use integer dot kernels. Other pairs expand to F32.
pub fn vec_dot(ty: Type, lhs: &[u8], rhs: &[u8]) -> Result<f32> {
    use Type::*;
    let (nx, bx) = ty.layout();
    let r = dot_type(ty);
    let (ny, by) = r.layout();
    let count = |len: usize, n: u64, b: u64| {
        if len % b as usize != 0 {
            return Err(invalid());
        }
        (len / b as usize)
            .checked_mul(n as usize)
            .ok_or_else(invalid)
    };
    if count(lhs.len(), nx, bx)? != count(rhs.len(), ny, by)? {
        return Err(invalid());
    }
    if !matches!(ty, Q4_0 | Q4_1 | Q5_0 | Q5_1) {
        return dot_row(ty, lhs, &decode_row(r, rhs)?);
    }
    let mut sum = 0.;
    for (a, b) in lhs
        .chunks_exact(bx as usize)
        .zip(rhs.chunks_exact(by as usize))
    {
        sum += match ty {
            Q4_0 => dot(array(a)?, array(b)?),
            Q4_1 => dot_q4_1(array(a)?, array(b)?),
            Q5_0 => dot_q5_0(array(a)?, array(b)?),
            _ => dot_q5_1(array(a)?, array(b)?),
        }
    }
    Ok(sum)
}
