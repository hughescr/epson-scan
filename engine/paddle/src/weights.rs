//! Zero-copy safetensors access: the file is mmapped once and exposed to the
//! GPU as one no-copy buffer; tensors are byte offsets into it.
//!
//! MLX 8-bit affine quantisation (group 64): a linear weight [out, in] is
//! stored as `weight` U32 [out, in/4] (four u8 codes per u32, element j of a
//! row is byte j of the row), `scales` and `biases` BF16 [out, in/64];
//! w = scale * q + bias. MLX writes no header padding, so in this file every
//! tensor starts at an address that is 2 mod 4: kernels read weights with
//! byte or u16 loads only.

use crate::sys::{Buf, Gpu, GpuError, Mmap};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    BF16,
    U32,
    F32,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Byte offset from the start of the file.
    pub offset: usize,
    pub len: usize,
}

/// A linear layer quantised MLX-style (or a dense bf16 one).
#[derive(Debug, Clone, Copy)]
pub enum Lin {
    Q8 { w: usize, scales: usize, biases: usize, out: usize, inp: usize },
    Bf16 { w: usize, out: usize, inp: usize },
}

impl Lin {
    pub fn out(&self) -> usize {
        match *self {
            Lin::Q8 { out, .. } | Lin::Bf16 { out, .. } => out,
        }
    }
    pub fn inp(&self) -> usize {
        match *self {
            Lin::Q8 { inp, .. } | Lin::Bf16 { inp, .. } => inp,
        }
    }
}

pub struct Weights {
    // Declared before `map` so it drops first: the buffer borrows the mapping.
    pub buf: Buf,
    map: Mmap,
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug)]
pub struct WeightError(pub String);
impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for WeightError {}
impl From<GpuError> for WeightError {
    fn from(e: GpuError) -> Self {
        WeightError(e.0)
    }
}

pub fn parse_header(bytes: &[u8]) -> Result<HashMap<String, TensorInfo>, WeightError> {
    let n = u64::from_le_bytes(
        bytes.get(..8).ok_or_else(|| WeightError("short file".into()))?.try_into().map_err(|_| WeightError("hdr".into()))?,
    );
    let n = usize::try_from(n).map_err(|_| WeightError("header size".into()))?;
    let hdr = bytes.get(8..8 + n).ok_or_else(|| WeightError("truncated header".into()))?;
    let v: Value = serde_json::from_slice(hdr).map_err(|e| WeightError(format!("header json: {e}")))?;
    let obj = v.as_object().ok_or_else(|| WeightError("header not an object".into()))?;
    let base = 8 + n;
    let mut out = HashMap::new();
    for (k, t) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = match t.get("dtype").and_then(Value::as_str) {
            Some("BF16") => DType::BF16,
            Some("U32") => DType::U32,
            Some("F32") => DType::F32,
            d => return Err(WeightError(format!("{k}: unsupported dtype {d:?}"))),
        };
        let shape: Vec<usize> = t
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| WeightError(format!("{k}: no shape")))?
            .iter()
            .map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or_else(|| WeightError("shape".into())))
            .collect::<Result<_, _>>()?;
        let off = t.get("data_offsets").and_then(Value::as_array).ok_or_else(|| WeightError(format!("{k}: no offsets")))?;
        let s = off.first().and_then(Value::as_u64).ok_or_else(|| WeightError("offset".into()))? as usize;
        let e = off.get(1).and_then(Value::as_u64).ok_or_else(|| WeightError("offset".into()))? as usize;
        let elem = match dtype {
            DType::BF16 => 2,
            DType::U32 | DType::F32 => 4,
        };
        if shape.iter().product::<usize>() * elem != e - s || base + e > bytes.len() {
            return Err(WeightError(format!("{k}: size mismatch")));
        }
        out.insert(k.clone(), TensorInfo { dtype, shape, offset: base + s, len: e - s });
    }
    Ok(out)
}

impl Weights {
    pub fn open(gpu: &Gpu, path: &Path) -> Result<Weights, WeightError> {
        let file = std::fs::File::open(path).map_err(|e| WeightError(format!("{}: {e}", path.display())))?;
        Weights::open_file(gpu, &file, path)
    }

    /// Map the opened file `file` (`path`: its name, for messages).
    pub fn open_file(gpu: &Gpu, file: &std::fs::File, path: &Path) -> Result<Weights, WeightError> {
        let map = Mmap::from_file(file).map_err(|e| WeightError(format!("{}: {e}", path.display())))?;
        let tensors = parse_header(map.bytes())?;
        let buf = gpu.buffer_over_mmap(&map)?;
        Ok(Weights { buf, map, tensors })
    }

    /// Bytes of the mapped model file.
    pub fn mapped_len(&self) -> usize {
        self.map.bytes().len()
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.tensors.get(name).ok_or_else(|| WeightError(format!("missing tensor {name}")))
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        let t = self.info(name)?;
        Ok(&self.map.bytes()[t.offset..t.offset + t.len])
    }

    /// A dense bf16 vector (norm weights, biases), returned as f32.
    pub fn vec_f32(&self, name: &str) -> Result<Vec<f32>, WeightError> {
        let t = self.info(name)?;
        if t.dtype != DType::BF16 {
            return Err(WeightError(format!("{name}: expected BF16")));
        }
        Ok(self.bytes(name)?.as_chunks::<2>().0.iter().map(|c| crate::num::bf16_to_f32(u16::from_le_bytes(*c))).collect())
    }

    pub fn offset(&self, name: &str) -> Result<usize, WeightError> {
        Ok(self.info(name)?.offset)
    }

    /// Resolve `prefix.weight` (+ `.scales`/`.biases` if quantised).
    pub fn lin(&self, prefix: &str) -> Result<Lin, WeightError> {
        let w = self.info(&format!("{prefix}.weight"))?;
        match w.dtype {
            DType::U32 => {
                let s = self.info(&format!("{prefix}.scales"))?;
                let b = self.info(&format!("{prefix}.biases"))?;
                let (out, inp) = (w.shape[0], w.shape[1] * 4);
                if s.shape != [out, inp / 64] || b.shape != s.shape {
                    return Err(WeightError(format!("{prefix}: bad quant shapes")));
                }
                Ok(Lin::Q8 { w: w.offset, scales: s.offset, biases: b.offset, out, inp })
            }
            DType::BF16 if w.shape.len() == 2 => Ok(Lin::Bf16 { w: w.offset, out: w.shape[0], inp: w.shape[1] }),
            _ => Err(WeightError(format!("{prefix}: unsupported weight layout"))),
        }
    }

    /// Dequantise rows of an MLX 8-bit table (embeddings) on the CPU,
    /// rounding each value to bf16 as MLX's dequantize does.
    pub fn dequant_rows_bf16(&self, prefix: &str) -> Result<(Vec<f32>, usize, usize), WeightError> {
        let Lin::Q8 { out, inp, .. } = self.lin(prefix)? else {
            return Err(WeightError(format!("{prefix}: not quantised")));
        };
        let q = self.bytes(&format!("{prefix}.weight"))?;
        let s = self.vec_f32(&format!("{prefix}.scales"))?;
        let b = self.vec_f32(&format!("{prefix}.biases"))?;
        let g = inp / 64;
        let mut v = vec![0f32; out * inp];
        for r in 0..out {
            for c in 0..inp {
                let (sc, bi) = (s[r * g + c / 64], b[r * g + c / 64]);
                v[r * inp + c] = crate::num::round_bf16(sc * f32::from(q[r * inp + c]) + bi);
            }
        }
        Ok((v, out, inp))
    }
}
