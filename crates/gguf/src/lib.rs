//! GGUF v2/v3 metadata and tensor containers, following ggml/src/gguf.cpp.
//! ```
//! let model = vexa_gguf::Model::default();
//! let bytes = model.encode()?;
//! assert_eq!(vexa_gguf::Model::parse(&bytes)?.version, 3);
//! # Ok::<(), std::io::Error>(())
//! ```
#![deny(missing_docs)]
#![forbid(unsafe_code)]
use std::{
    collections::HashSet,
    io::{self, Read, Result},
    path::Path,
};
/// General and tokenizer keys from src/llama-arch.cpp.
pub mod keys;
fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GGUF field or layout")
}
fn check(ok: bool) -> Result<()> {
    ok.then_some(()).ok_or_else(bad)
}
/// Read a stable anonymous mmap snapshot for use with [Model::parse].
/// Copies the file once so concurrent file mutation cannot invalidate slices.
pub fn snapshot(path: impl AsRef<Path>) -> Result<memmap2::Mmap> {
    let mut file = std::fs::File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).map_err(|_| bad())?;
    check(len >= 24)?;
    let mut buf = memmap2::MmapMut::map_anon(len)?;
    file.read_exact(&mut buf)?;
    buf.make_read_only()
}
struct Reader<'a> {
    rest: &'a [u8],
    big: bool,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.rest.split_at_checked(n).ok_or_else(bad)?;
        self.rest = b;
        Ok(a)
    }
    fn num<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a: [u8; N] = self.take(N)?.try_into().map_err(|_| bad())?;
        if self.big {
            a.reverse()
        }
        Ok(a)
    }
    fn tag(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.num()?))
    }
    fn count(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.num()?)).map_err(|_| bad())
    }
    fn string(&mut self) -> Result<&'a [u8]> {
        let n = self.count()?;
        self.take(n)
    }
    fn name(&mut self) -> Result<&'a str> {
        let s = self.string()?;
        check(!s.contains(&0))?;
        std::str::from_utf8(s).map_err(|_| bad())
    }
}
struct Writer {
    buf: Vec<u8>,
    big: bool,
}
impl Writer {
    fn num<const N: usize>(&mut self, mut a: [u8; N]) {
        if self.big {
            a.reverse()
        }
        self.buf.extend(a)
    }
    fn tag(&mut self, t: u32) {
        self.num(t.to_le_bytes())
    }
    fn count(&mut self, n: usize) {
        self.num((n as u64).to_le_bytes())
    }
    fn string(&mut self, s: &[u8]) {
        self.count(s.len());
        self.buf.extend(s)
    }
}
macro_rules! values{
($($id:literal => $variant:ident : $ty:ty),*)=>{
/// A gguf_kv value. String payloads can contain arbitrary tokenizer bytes.
#[derive(Debug,PartialEq)]
pub enum Value<'a>{
$(#[doc=concat!("GGUF scalar ", stringify!($variant), ".")] $variant($ty),)*
/// GGUF_TYPE_BOOL.
Bool(bool),
/// GGUF_TYPE_STRING.
Bytes(&'a[u8]),
/// GGUF_TYPE_ARRAY with element type code and homogeneous elements.
Array(u32,Vec<Self>)
}
impl<'a> Value<'a>{
fn tag(&self)->u32{match self{$(Self::$variant(_)=>$id,)*Self::Bool(_)=>7,Self::Bytes(_)=>8,Self::Array(..)=>9}}
fn read(r:&mut Reader<'a>,tag:u32)->Result<Self>{Ok(match tag{
$($id=>Self::$variant(<$ty>::from_le_bytes(r.num()?)),)*
7=>Self::Bool(r.take(1)?[0]!=0),8=>Self::Bytes(r.string()?),
9=>{let t=r.tag()?;check(t<=12&&t!=9)?;let n=r.count()?;check(n<=r.rest.len())?;
let mut items=Vec::new();for _ in 0..n{items.push(Self::read(r,t)?)}Self::Array(t,items)}
_=>return Err(bad())})}
fn write(&self,w:&mut Writer)->Result<()>{match self{
$(Self::$variant(x)=>w.num(x.to_le_bytes()),)*
Self::Bool(x)=>w.buf.push(u8::from(*x)),Self::Bytes(s)=>w.string(s),
Self::Array(t,items)=>{check(*t<=12&&*t!=9)?;w.tag(*t);w.count(items.len());for x in items{check(x.tag()==*t)?;x.write(w)?}}
}Ok(())}
}
}}
values!(0=>U8:u8,1=>I8:i8,2=>U16:u16,3=>I16:i16,4=>U32:u32,5=>I32:i32,6=>F32:f32,10=>U64:u64,11=>I64:i64,12=>F64:f64);
/// Tensor descriptor and unpadded bytes in file byte order (gguf_tensor_info).
#[derive(Debug, PartialEq)]
pub struct Tensor<'a> {
    /// Unique ggml tensor name.
    pub name: &'a str,
    /// Dimensions in ne order, fastest first.
    pub dims: Vec<u64>,
    /// Numeric ggml_type.
    pub dtype: u32,
    /// Encoded blocks, excluding alignment padding.
    pub data: &'a [u8],
}
// mirrors: ggml/src/ggml.c::type_traits and ggml-common.h block layouts
fn size(dtype: u32, dims: &[u64]) -> Result<usize> {
    let (block, bytes) = ggml::Type::try_from(dtype)?.layout();
    check(dims.len() <= 4 && dims.first().copied().unwrap_or(1) % block == 0)?;
    let n = dims
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d.max(1)))
        .ok_or_else(bad)?;
    check(n <= i64::MAX as u64)?;
    if dims.contains(&0) {
        return Ok(0);
    }
    usize::try_from((n / block).checked_mul(bytes).ok_or_else(bad)?).map_err(|_| bad())
}
/// Ordered gguf_context borrowing strings and tensor data.
#[derive(Debug, PartialEq)]
pub struct Model<'a> {
    /// GGUF format version.
    pub version: u32,
    /// True for big-endian metadata and descriptors.
    pub big_endian: bool,
    /// Metadata in serialization order.
    pub metadata: Vec<(&'a str, Value<'a>)>,
    /// Tensors in data order.
    pub tensors: Vec<Tensor<'a>>,
}
impl Default for Model<'_> {
    fn default() -> Self {
        Self {
            version: 3,
            big_endian: false,
            metadata: vec![],
            tensors: vec![],
        }
    }
}
fn pad(n: usize, a: usize) -> Result<usize> {
    n.checked_next_multiple_of(a).ok_or_else(bad)
}
impl<'a> Model<'a> {
    /// Read general.alignment with the GGUF default of 32.
    pub fn alignment(&self) -> Result<usize> {
        match self
            .metadata
            .iter()
            .find(|x| x.0 == keys::GENERAL_ALIGNMENT)
        {
            None => Ok(32),
            Some((_, Value::U32(a))) if a.is_power_of_two() => Ok(*a as usize),
            _ => Err(bad()),
        }
    }
    // mirrors: ggml/src/gguf.cpp::gguf_init_from_reader
    /// Validate a complete GGUF and borrow its tensor payloads.
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        let mut r = Reader {
            rest: input,
            big: false,
        };
        check(r.take(4)? == b"GGUF")?;
        let v = r.tag()?;
        r.big = v > 3;
        let version = if r.big { v.swap_bytes() } else { v };
        check(matches!(version, 2 | 3))?;
        let nt = r.count()?;
        let nk = r.count()?;
        let mut m = Self {
            version,
            big_endian: r.big,
            ..Self::default()
        };
        let mut names = HashSet::new();
        for _ in 0..nk {
            let key = r.name()?;
            check(!key.is_empty() && names.insert(key))?;
            let t = r.tag()?;
            m.metadata.push((key, Value::read(&mut r, t)?))
        }
        let a = m.alignment()?;
        names.clear();
        let mut total = 0;
        for _ in 0..nt {
            let name = r.name()?;
            check(name.len() < 64 && names.insert(name))?;
            let rank = r.tag()?;
            check(rank <= 4)?;
            let mut dims = vec![];
            for _ in 0..rank {
                dims.push(u64::from_le_bytes(r.num()?))
            }
            let dtype = r.tag()?;
            check(r.count()? == total)?;
            total = total
                .checked_add(pad(size(dtype, &dims)?, a)?)
                .ok_or_else(bad)?;
            m.tensors.push(Tensor {
                name,
                dims,
                dtype,
                data: &[],
            });
        }
        if nt > 0 {
            let pos = input.len() - r.rest.len();
            r.take(pad(pos, a)? - pos)?;
            for t in &mut m.tensors {
                let len = size(t.dtype, &t.dims)?;
                t.data = &r.take(pad(len, a)?)?[..len];
            }
        }
        Ok(m)
    }
    // mirrors: ggml/src/gguf.cpp::gguf_writer_base
    /// Serialize descriptors and payloads with canonical zero padding.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut w = Writer {
            buf: b"GGUF".to_vec(),
            big: self.big_endian,
        };
        check(matches!(self.version, 2 | 3))?;
        w.tag(self.version);
        w.count(self.tensors.len());
        w.count(self.metadata.len());
        let mut names = HashSet::new();
        for (key, v) in &self.metadata {
            check(!key.is_empty() && !key.contains('\0') && names.insert(*key))?;
            w.string(key.as_bytes());
            w.tag(v.tag());
            v.write(&mut w)?
        }
        names.clear();
        let a = self.alignment()?;
        let mut off = 0usize;
        for t in &self.tensors {
            check(
                t.name.len() < 64
                    && !t.name.contains('\0')
                    && names.insert(t.name)
                    && size(t.dtype, &t.dims)? == t.data.len(),
            )?;
            w.string(t.name.as_bytes());
            w.tag(t.dims.len() as u32);
            for d in &t.dims {
                w.num(d.to_le_bytes())
            }
            w.tag(t.dtype);
            w.count(off);
            off = off.checked_add(pad(t.data.len(), a)?).ok_or_else(bad)?;
        }
        if !self.tensors.is_empty() {
            w.buf.resize(pad(w.buf.len(), a)?, 0);
        }
        for t in &self.tensors {
            w.buf.extend(t.data);
            w.buf.resize(pad(w.buf.len(), a)?, 0)
        }
        Ok(w.buf)
    }
}
