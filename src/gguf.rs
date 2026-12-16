//! GGUF container parser (versions 2 and 3).
//!
//! The file is memory-mapped; tensor data is never copied. Every length read from the
//! file is bounds-checked and capped so a malicious file cannot trigger huge
//! allocations or out-of-bounds reads.

use crate::error::{Error, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[cfg(target_endian = "big")]
compile_error!("tinyllm supports little-endian hosts only");

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING: u64 = 1 << 24;
const MAX_ARRAY: u64 = 1 << 26;
const MAX_KV: u64 = 1 << 20;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_DIMS: u32 = 8;
const MAX_DEPTH: u32 = 4;
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) if v >= 0 => Some(v as u64),
            MetaValue::I16(v) if v >= 0 => Some(v as u64),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            MetaValue::I8(v) => Some(v as i64),
            MetaValue::I16(v) => Some(v as i64),
            MetaValue::I32(v) => Some(v as i64),
            MetaValue::I64(v) => Some(v),
            _ => self.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetaValue::Bool(b) => Some(b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Tensor storage types this engine can compute with.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<GgmlType> {
        match id {
            0 => Some(GgmlType::F32),
            1 => Some(GgmlType::F16),
            2 => Some(GgmlType::Q4_0),
            8 => Some(GgmlType::Q8_0),
            10 => Some(GgmlType::Q2_K),
            11 => Some(GgmlType::Q3_K),
            12 => Some(GgmlType::Q4_K),
            13 => Some(GgmlType::Q5_K),
            14 => Some(GgmlType::Q6_K),
            15 => Some(GgmlType::Q8_K),
            _ => None,
        }
    }
    /// Elements per block.
    pub fn block_elems(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4_0 | GgmlType::Q8_0 => 32,
            GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q8_K => 256,
        }
    }
    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2_K => 84,
            GgmlType::Q3_K => 110,
            GgmlType::Q4_K => 144,
            GgmlType::Q5_K => 176,
            GgmlType::Q6_K => 210,
            GgmlType::Q8_K => 292,
        }
    }
    /// Bytes needed for a row of `n` elements (`n` must be a multiple of the block size).
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_elems() * self.block_bytes()
    }
}

/// Human-readable name for any ggml type id (supported or not).
pub fn type_name(id: u32) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions as stored: `dims[0]` is the contiguous (innermost) dimension.
    pub dims: Vec<u64>,
    pub ty_id: u32,
    /// Offset relative to the start of the tensor-data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> Result<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::Format(format!("tensor '{}' has an overflowing shape", self.name)))
    }
    pub fn ggml_type(&self) -> Result<GgmlType> {
        GgmlType::from_id(self.ty_id).ok_or_else(|| {
            Error::Unsupported(format!(
                "tensor '{}' uses type {} (id {}); supported: F32, F16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K",
                self.name,
                type_name(self.ty_id),
                self.ty_id
            ))
        })
    }
    pub fn byte_size(&self) -> Result<u64> {
        let n = self.n_elements()?;
        let ty = self.ggml_type()?;
        let be = ty.block_elems() as u64;
        if n % be != 0 {
            return Err(Error::Format(format!(
                "tensor '{}' has {} elements, not a multiple of block size {}",
                self.name, n, be
            )));
        }
        Ok(n / be * ty.block_bytes() as u64)
    }
}

/// Parsed header: metadata, tensor table, and where tensor data begins.
#[derive(Debug)]
pub struct Header {
    pub version: u32,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::Format("unexpected end of file".into()))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(Error::Format(format!("string length {len} exceeds limit")));
        }
        let b = self.take(len as usize)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.u32()? as i32),
            6 => MetaValue::F32(f32::from_bits(self.u32()?)),
            7 => match self.u8()? {
                0 => MetaValue::Bool(false),
                1 => MetaValue::Bool(true),
                b => return Err(Error::Format(format!("invalid bool byte {b}"))),
            },
            8 => MetaValue::Str(self.string()?),
            9 => {
                if depth >= MAX_DEPTH {
                    return Err(Error::Format("metadata arrays nested too deeply".into()));
                }
                let elem_ty = self.u32()?;
                let len = self.u64()?;
                if len > MAX_ARRAY {
                    return Err(Error::Format(format!("array length {len} exceeds limit")));
                }
                // Every element takes at least one byte, so a valid array cannot be
                // longer than the bytes that remain. Reject before allocating.
                if len as usize > self.remaining() {
                    return Err(Error::Format("array longer than remaining file".into()));
                }
                let mut v = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    v.push(self.value(elem_ty, depth + 1)?);
                }
                MetaValue::Array(v)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(f64::from_bits(self.u64()?)),
            t => return Err(Error::Format(format!("unknown metadata value type {t}"))),
        })
    }
}

/// Parse the header from the start of a GGUF file image.
pub fn parse_header(buf: &[u8]) -> Result<Header> {
    let mut r = Reader { buf, pos: 0 };
    if r.take(4)? != GGUF_MAGIC {
        return Err(Error::Format("not a GGUF file (bad magic)".into()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(Error::Unsupported(format!("GGUF version {version} (supported: 2, 3)")));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
        return Err(Error::Format("tensor or metadata count exceeds limit".into()));
    }
    let mut metadata = HashMap::new();
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let val = r.value(ty, 0)?;
        metadata.insert(key, val);
    }
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(Error::Format(format!("tensor '{name}' has {n_dims} dimensions")));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ty_id = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo { name, dims, ty_id, offset });
    }
    let alignment = metadata.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(Error::Format(format!("invalid alignment {alignment}")));
    }
    let pos = r.pos as u64;
    let data_offset = pos.div_ceil(alignment) * alignment;
    Ok(Header { version, metadata, tensors, data_offset })
}

/// A memory-mapped GGUF file.
pub struct GgufFile {
    mmap: Mmap,
    pub header: Header,
    index: HashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile> {
        let file =
            File::open(path.as_ref()).map_err(|e| Error::Io(format!("{}: {e}", path.as_ref().display())))?;
        // SAFETY: the mapping is read-only. As with any mmap, truncating the file while
        // it is mapped can fault; models must not be modified in place while in use.
        let mmap = unsafe { Mmap::map(&file)? };
        let header = parse_header(&mmap)?;
        let file_len = mmap.len() as u64;
        if header.data_offset > file_len {
            return Err(Error::Format("tensor data section starts past end of file".into()));
        }
        let avail = file_len - header.data_offset;
        let mut index = HashMap::new();
        for (i, t) in header.tensors.iter().enumerate() {
            // Unsupported types are allowed in the table (so `info` can list them);
            // size checks apply only when the type is understood.
            if let Ok(size) = t.byte_size() {
                let end = t.offset.checked_add(size);
                if end.map_or(true, |e| e > avail) {
                    return Err(Error::Format(format!("tensor '{}' extends past end of file", t.name)));
                }
            }
            index.insert(t.name.clone(), i);
        }
        Ok(GgufFile { mmap, header, index })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }

    /// Absolute byte range of a tensor inside the mapped file.
    pub fn tensor_range(&self, t: &TensorInfo) -> Result<(usize, usize)> {
        let size = t.byte_size()? as usize;
        let start = (self.header.data_offset + t.offset) as usize;
        Ok((start, start + size))
    }

    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let (s, e) = self.tensor_range(t)?;
        Ok(&self.mmap[s..e])
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.header.metadata.get(key)
    }
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(|v| v.as_u64())
    }
    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta(key).and_then(|v| v.as_f32())
    }
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(|v| v.as_str())
    }
    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.meta(key).and_then(|v| v.as_bool())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(buf: &mut Vec<u8>, v: &str) {
        buf.extend((v.len() as u64).to_le_bytes());
        buf.extend(v.as_bytes());
    }

    fn minimal(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(n_tensors.to_le_bytes());
        b.extend(n_kv.to_le_bytes());
        b
    }

    #[test]
    fn parses_scalar_and_array_metadata() {
        let mut b = minimal(0, 3);
        s(&mut b, "a.u32");
        b.extend(4u32.to_le_bytes());
        b.extend(7u32.to_le_bytes());
        s(&mut b, "a.str");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "hello");
        s(&mut b, "a.arr");
        b.extend(9u32.to_le_bytes());
        b.extend(5u32.to_le_bytes()); // i32 elements
        b.extend(2u64.to_le_bytes());
        b.extend((-1i32).to_le_bytes());
        b.extend(9i32.to_le_bytes());
        let h = parse_header(&b).unwrap();
        assert_eq!(h.metadata["a.u32"].as_u64(), Some(7));
        assert_eq!(h.metadata["a.str"].as_str(), Some("hello"));
        let arr = h.metadata["a.arr"].as_array().unwrap();
        assert_eq!(arr[0].as_i64(), Some(-1));
        assert_eq!(arr[1].as_i64(), Some(9));
        assert_eq!(h.data_offset % 32, 0);
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        assert!(matches!(parse_header(b"NOPE\0\0\0\0"), Err(Error::Format(_))));
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(99u32.to_le_bytes());
        b.extend([0u8; 16]);
        assert!(matches!(parse_header(&b), Err(Error::Unsupported(_))));
    }

    #[test]
    fn rejects_truncation_at_every_length() {
        let mut b = minimal(1, 1);
        s(&mut b, "k");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "v");
        s(&mut b, "t");
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        assert!(parse_header(&b).is_ok());
        for n in 0..b.len() {
            assert!(parse_header(&b[..n]).is_err(), "prefix of {n} bytes must fail");
        }
    }

    #[test]
    fn rejects_allocation_bombs() {
        // array claiming 2^26 elements in a tiny file
        let mut b = minimal(0, 1);
        s(&mut b, "k");
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend((1u64 << 26).to_le_bytes());
        assert!(parse_header(&b).is_err());
        // string longer than the file
        let mut b = minimal(0, 1);
        b.extend((1u64 << 20).to_le_bytes());
        assert!(parse_header(&b).is_err());
        // absurd counts
        assert!(parse_header(&minimal(u64::MAX, 0)).is_err());
        assert!(parse_header(&minimal(0, u64::MAX)).is_err());
    }

    #[test]
    fn rejects_deeply_nested_arrays() {
        let mut b = minimal(0, 1);
        s(&mut b, "k");
        b.extend(9u32.to_le_bytes());
        for _ in 0..10 {
            b.extend(9u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
        }
        b.extend([0u8; 64]);
        assert!(parse_header(&b).is_err());
    }

    #[test]
    fn tensor_sizes() {
        let t = TensorInfo { name: "w".into(), dims: vec![64, 3], ty_id: 8, offset: 0 };
        assert_eq!(t.byte_size().unwrap(), 64 / 32 * 34 * 3);
        let bad = TensorInfo { name: "w".into(), dims: vec![33], ty_id: 2, offset: 0 };
        assert!(bad.byte_size().is_err());
        let unsup = TensorInfo { name: "w".into(), dims: vec![256], ty_id: 3, offset: 0 };
        assert!(matches!(unsup.byte_size(), Err(Error::Unsupported(_))));
        let ovf = TensorInfo { name: "w".into(), dims: vec![u64::MAX, 2], ty_id: 0, offset: 0 };
        assert!(ovf.n_elements().is_err());
    }
}
