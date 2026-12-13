//! Zero-copy safetensors weights: the file is mmapped once and wrapped as a
//! single no-copy Metal buffer; kernels address tensors by byte offset.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::sys::{Buf, Gpu, Mmap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    BF16,
    U32,
    F32,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::BF16 => 2,
            DType::U32 | DType::F32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Absolute byte offset in the file (and in the Metal buffer).
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Deserialize)]
struct RawInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct Weights {
    // Field order matters: `buf` must drop before `mmap` unmaps its memory.
    buf: Buf,
    pub tensors: HashMap<String, TensorInfo>,
    mmap: Mmap,
}

/// Parses a safetensors header (8-byte little-endian length + JSON).
pub fn parse_header(bytes: &[u8]) -> Result<HashMap<String, TensorInfo>, String> {
    let n = u64::from_le_bytes(bytes.get(..8).ok_or("short file")?.try_into().map_err(|_| "header")?);
    let n = usize::try_from(n).map_err(|_| "header length")?;
    let json = bytes.get(8..8 + n).ok_or("truncated header")?;
    let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(json).map_err(|e| format!("header json: {e}"))?;
    let base = 8 + n;
    let mut out = HashMap::new();
    for (name, v) in raw {
        if name == "__metadata__" {
            continue;
        }
        let r: RawInfo = serde_json::from_value(v).map_err(|e| format!("{name}: {e}"))?;
        let dtype = match r.dtype.as_str() {
            "BF16" => DType::BF16,
            "U32" => DType::U32,
            "F32" => DType::F32,
            d => return Err(format!("{name}: unsupported dtype {d}")),
        };
        let [a, b] = r.data_offsets;
        let nbytes = b - a;
        let expect: usize = r.shape.iter().product::<usize>() * dtype.size();
        if nbytes != expect {
            return Err(format!("{name}: {nbytes} bytes, shape implies {expect}"));
        }
        let offset = base + a;
        if offset % 4 != 0 {
            return Err(format!("{name}: offset {offset} not 4-byte aligned"));
        }
        if offset + nbytes > bytes.len() {
            return Err(format!("{name}: data past end of file"));
        }
        out.insert(name, TensorInfo { dtype, shape: r.shape, offset, nbytes });
    }
    Ok(out)
}

impl Weights {
    pub fn open(gpu: &Gpu, path: &Path) -> Result<Weights, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Weights::open_file(gpu, &file, path)
    }

    /// Map the opened file `file` (`path`: its name, for messages).
    pub fn open_file(gpu: &Gpu, file: &std::fs::File, path: &Path) -> Result<Weights, String> {
        let mmap = Mmap::from_file(file).map_err(|e| format!("mmap {}: {e}", path.display()))?;
        let tensors = parse_header(mmap.bytes())?;
        let buf = gpu.buffer_nocopy(&mmap);
        Ok(Weights { buf, tensors, mmap })
    }

    pub fn buf(&self) -> &Buf {
        &self.buf
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    /// Checks dtype and shape, returning the byte offset.
    pub fn expect(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<usize, String> {
        let t = self.get(name)?;
        if t.dtype != dtype || t.shape != shape {
            return Err(format!("{name}: expected {dtype:?}{shape:?}, file has {:?}{:?}", t.dtype, t.shape));
        }
        Ok(t.offset)
    }

    /// Raw bytes of a tensor (CPU view of the same mapping).
    pub fn bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.get(name)?;
        Ok(&self.mmap.bytes()[t.offset..t.offset + t.nbytes])
    }

    /// A bf16 tensor widened to f32 on the CPU (for small tables).
    pub fn f32_of_bf16(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.get(name)?;
        if t.dtype != DType::BF16 {
            return Err(format!("{name} is {:?}, not BF16", t.dtype));
        }
        Ok(self.bytes(name)?.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
    }
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip() {
        let json = br#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"__metadata__":{"format":"mlx"}}"#;
        let mut pad = json.to_vec();
        while !(8 + pad.len()).is_multiple_of(4) {
            pad.push(b' ');
        }
        let mut file = (pad.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&pad);
        file.extend_from_slice(&[0u8; 12]);
        let h = parse_header(&file).unwrap();
        let a = &h["a"];
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.offset, 8 + pad.len());
        assert_eq!(a.nbytes, 12);
    }

    #[test]
    fn bf16_widen() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
    }
}
