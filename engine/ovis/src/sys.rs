//! The only module allowed to use `unsafe`: a thin Metal wrapper over
//! objc2-metal and a read-only file mmap.
//!
//! Patterned on erisinky's `src/metal.rs` (GPL-3.0-or-later,
//! https://github.com/Eriskii/erisinky), adapted for this engine.
#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceOptions,
    MTLSize,
};

// MTLCreateSystemDefaultDevice lives in CoreGraphics (see objc2-metal docs).
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Apple Silicon VM page size; no-copy Metal buffers need page-aligned
/// pointer and length.
pub const PAGE: usize = 16384;

/// Read-only memory map of a whole file.
pub struct Mmap {
    ptr: NonNull<u8>,
    len: usize,
    map_len: usize,
}

// SAFETY: the mapping is read-only and never remapped while `Mmap` lives, so
// sharing the pointer across threads is sound.
unsafe impl Send for Mmap {}
// SAFETY: as above; only shared reads happen through `&Mmap`.
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Maps `path` read-only. The file must not be truncated or rewritten
    /// while mapped (the LM Studio store is treated as immutable).
    pub fn open(path: &Path) -> std::io::Result<Mmap> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(|_| std::io::Error::other("file too large"))?;
        if len == 0 {
            return Err(std::io::Error::other("empty file"));
        }
        let map_len = len.div_ceil(PAGE) * PAGE;
        // SAFETY: fd is valid for the duration of the call; a PROT_READ,
        // MAP_SHARED mapping of an open regular file. The tail of the last page
        // past EOF reads as zeros; we never map whole pages past EOF.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| std::io::Error::other("null mmap"))?;
        Ok(Mmap { ptr, len, map_len })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` points to `len` readable bytes for the life of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn map_len(&self) -> usize {
        self.map_len
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly the region mapped in `open`. Any Metal
        // buffer wrapping it is owned by `Weights`, which drops it first.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.map_len);
        }
    }
}

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Plain-old-data element types that may be copied in and out of GPU buffers.
pub trait Pod: Copy + Default + 'static {}
impl Pod for f32 {}
impl Pod for u32 {}
impl Pod for i32 {}
impl Pod for u16 {}
impl Pod for u8 {}

pub struct Gpu {
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    psos: Mutex<HashMap<String, Pso>>,
}

impl Gpu {
    /// Creates the default device and compiles `src` into one library.
    pub fn new(src: &str) -> Result<Gpu, String> {
        let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = dev.newCommandQueue().ok_or("no command queue")?;
        let opts = MTLCompileOptions::new();
        // Safe math: parity with the reference matters more than the last few
        // percent; exp/tanh/division stay IEEE-accurate.
        opts.setMathMode(MTLMathMode::Safe);
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .map_err(|e| format!("Metal compile failed:\n{}", e.localizedDescription()))?;
        Ok(Gpu { dev, queue, lib, psos: Mutex::new(HashMap::new()) })
    }

    pub fn device_name(&self) -> String {
        self.dev.name().to_string()
    }

    /// Pipeline for kernel `name`, compiled on first use.
    pub fn pso(&self, name: &str) -> Pso {
        let mut cache = self.psos.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = cache.get(name) {
            return p.clone();
        }
        let f = self.lib.newFunctionWithName(&NSString::from_str(name)).unwrap_or_else(|| panic!("kernel {name} missing"));
        let p = self.dev.newComputePipelineStateWithFunction_error(&f).unwrap_or_else(|e| panic!("pso {name}: {}", e.localizedDescription()));
        cache.insert(name.to_string(), p.clone());
        p
    }

    /// Shared-storage buffer of `len` bytes, zero-filled by Metal.
    pub fn buffer(&self, len: usize) -> Buf {
        self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).expect("Metal buffer allocation failed")
    }

    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Buf {
        let b = self.buffer(std::mem::size_of_val(data));
        write(&b, 0, data);
        b
    }

    /// Wraps the whole mapping as a Metal buffer without copying.
    pub fn buffer_nocopy(&self, m: &Mmap) -> Buf {
        // SAFETY: `m.ptr` is page-aligned (from mmap) and `m.map_len` is a
        // multiple of PAGE; the region stays mapped until `Mmap` drops, and the
        // owner (`Weights`) drops this buffer before the mapping. No
        // deallocator: unmapping is `Mmap`'s job. GPU access is read-only.
        unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(m.ptr.cast::<c_void>(), m.map_len, MTLResourceOptions::StorageModeShared, None)
                .expect("no-copy buffer failed (needs page-aligned pointer and length)")
        }
    }

    pub fn cmd(&self) -> Cmd {
        // Retained references: buffers stay alive for the command buffer's life
        // without extra bookkeeping; the cost is negligible at our dispatch counts.
        Cmd { cb: self.queue.commandBuffer().expect("command buffer") }
    }
}

/// Length of a buffer in bytes.
pub fn len(buf: &Buf) -> usize {
    buf.length()
}

/// Copies `data` into `buf` at element offset `off`.
pub fn write<T: Pod>(buf: &Buf, off: usize, data: &[T]) {
    let n = std::mem::size_of_val(data);
    let start = off * std::mem::size_of::<T>();
    assert!(start + n <= buf.length(), "write past end of buffer");
    // SAFETY: bounds checked above; shared-storage buffers expose CPU-visible
    // contents; callers only write while no command buffer uses `buf`.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), buf.contents().as_ptr().cast::<u8>().add(start), n);
    }
}

/// Reads `n` elements of `T` from `buf` starting at element offset `off`.
pub fn read<T: Pod>(buf: &Buf, off: usize, n: usize) -> Vec<T> {
    let start = off * std::mem::size_of::<T>();
    let bytes = n * std::mem::size_of::<T>();
    assert!(start + bytes <= buf.length(), "read past end of buffer");
    let mut out = vec![T::default(); n];
    // SAFETY: bounds checked above; T is Pod; callers read after the command
    // buffer that wrote `buf` completed.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents().as_ptr().cast::<u8>().add(start), out.as_mut_ptr().cast::<u8>(), bytes);
    }
    out
}

pub struct Cmd {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Cmd {
    /// One compute encoder; dispatches run serially (each sees the previous
    /// dispatch's writes) unless `concurrent` is set.
    pub fn encoder(&self) -> Enc {
        Enc { e: self.cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Serial).expect("compute encoder") }
    }

    pub fn commit(&self) {
        self.cb.commit();
    }

    /// Waits and returns GPU execution time in seconds.
    pub fn wait(&self) -> Result<f64, String> {
        self.cb.waitUntilCompleted();
        if self.cb.status() == MTLCommandBufferStatus::Error {
            let msg = self.cb.error().map(|e| e.localizedDescription().to_string());
            return Err(format!("command buffer failed: {msg:?}"));
        }
        Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime())
    }
}

pub struct Enc {
    e: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

/// A buffer binding: buffer plus byte offset.
#[derive(Clone, Copy)]
pub struct Arg<'a> {
    pub buf: &'a Buf,
    pub off: usize,
}

impl<'a> From<&'a Buf> for Arg<'a> {
    fn from(buf: &'a Buf) -> Self {
        Arg { buf, off: 0 }
    }
}

impl Enc {
    /// Encodes one dispatch: `bufs` bound at indices 0.., then `params` (a
    /// `#[repr(C)]` struct matching the kernel's `constant` argument) bound
    /// at index `bufs.len()`.
    pub fn dispatch<P: Copy>(&self, pso: &Pso, bufs: &[Arg<'_>], params: &P, groups: (usize, usize, usize), threads: usize) {
        self.e.setComputePipelineState(pso);
        for (i, a) in bufs.iter().enumerate() {
            assert!(a.off < a.buf.length(), "binding offset past end of buffer");
            // SAFETY: buffer retained by the encoder (retained-reference command
            // buffer); offset bounds-checked above; index is small and in range
            // (kernels declare ≤ 31 buffer arguments).
            unsafe { self.e.setBuffer_offset_atIndex(Some(a.buf), a.off, i) };
        }
        let p = NonNull::from(params).cast::<c_void>();
        // SAFETY: `params` is a valid, initialised value of size_of::<P>()
        // bytes; Metal copies it during the call.
        unsafe { self.e.setBytes_length_atIndex(p, std::mem::size_of::<P>(), bufs.len()) };
        self.e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: groups.0, height: groups.1, depth: groups.2 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
    }

    pub fn barrier(&self) {
        self.e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    pub fn end(self) {
        self.e.endEncoding();
    }
}
