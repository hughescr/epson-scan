//! The only module with `unsafe`: a read-only file mmap and a thin Metal
//! compute wrapper over objc2-metal. Everything above this module is safe Rust.
//!
//! Wrapper shape follows erisinky's `metal.rs` (GPL-3.0-or-later,
//! https://github.com/Eriskii/erisinky): one device, one queue, pipelines by
//! kernel name, buffers in shared storage, zero-copy weight buffer over mmap.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;

/// Apple Silicon VM page size; mmap lengths and no-copy buffers are rounded to it.
pub const PAGE: usize = 16384;

/// Read-only, page-aligned memory map of a whole file.
pub struct Mmap {
    ptr: NonNull<u8>,
    file_len: usize,
    map_len: usize,
}

// SAFETY: the mapping is read-only (PROT_READ) and never mutated through this
// type, so sharing the pointer across threads is sound.
unsafe impl Send for Mmap {}
// SAFETY: as above; only shared reads.
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> std::io::Result<Mmap> {
        let file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len()).map_err(std::io::Error::other)?;
        if file_len == 0 {
            return Err(std::io::Error::other("empty file"));
        }
        let map_len = file_len.div_ceil(PAGE) * PAGE;
        // SAFETY: fd is valid for the duration of the call; a null hint lets the
        // kernel pick a page-aligned address; PROT_READ + MAP_SHARED maps the file
        // read-only. The result is checked against MAP_FAILED before use.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| std::io::Error::other("mmap returned null"))?;
        Ok(Mmap { ptr, file_len, map_len })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: ptr is a live PROT_READ mapping of at least file_len bytes that
        // lives as long as self; the file is not truncated by this process.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.file_len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: ptr/map_len are exactly what mmap returned/was given.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.map_len);
        }
    }
}

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

#[derive(Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for GpuError {}

pub struct Gpu {
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Second queue, so vision work of one batch can run while the decode of
    /// another batch is in flight on `queue` (command buffers from different
    /// queues may execute concurrently on the GPU).
    queue2: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    psos: HashMap<String, Pso>,
    /// When set (env PADDLE_PROFILE), every dispatch runs in its own command
    /// buffer and its GPU time is added here per kernel name (slow; for profiling).
    profile: Option<std::cell::RefCell<HashMap<String, (f64, usize)>>>,
}

impl Gpu {
    /// Compile `src` with precise math (parity matters more than the last few %)
    /// and build a pipeline for each kernel name.
    pub fn new(src: &str, kernels: &[&str]) -> Result<Gpu, GpuError> {
        let dev = MTLCreateSystemDefaultDevice().ok_or_else(|| GpuError("no Metal device".into()))?;
        let queue = dev.newCommandQueue().ok_or_else(|| GpuError("no command queue".into()))?;
        let queue2 = dev.newCommandQueue().ok_or_else(|| GpuError("no command queue".into()))?;
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .map_err(|e| GpuError(format!("Metal compile failed: {}", e.localizedDescription())))?;
        let mut psos = HashMap::new();
        for &k in kernels {
            let f = lib.newFunctionWithName(&NSString::from_str(k)).ok_or_else(|| GpuError(format!("kernel {k} missing")))?;
            let p = dev
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| GpuError(format!("pipeline {k}: {}", e.localizedDescription())))?;
            psos.insert(k.to_string(), p);
        }
        let profile = std::env::var_os("PADDLE_PROFILE").map(|_| std::cell::RefCell::new(HashMap::new()));
        Ok(Gpu { dev, queue, queue2, psos, profile })
    }

    /// Whether profile mode (every dispatch timed alone) is on.
    pub fn profiling(&self) -> bool {
        self.profile.is_some()
    }

    /// Per-kernel (GPU seconds, dispatches) collected in profile mode, sorted by time.
    pub fn take_profile(&self) -> Vec<(String, f64, usize)> {
        let Some(p) = &self.profile else { return Vec::new() };
        let mut v: Vec<_> = p.borrow_mut().drain().map(|(k, (t, n))| (k, t, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    pub fn buffer(&self, len: usize) -> Result<Buf, GpuError> {
        self.dev
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| GpuError(format!("alloc {len} bytes failed")))
    }

    pub fn buffer_from<T: Copy>(&self, data: &[T]) -> Result<Buf, GpuError> {
        let n = std::mem::size_of_val(data);
        let b = self.buffer(n)?;
        // SAFETY: b has at least n bytes of CPU-visible shared storage, freshly
        // allocated so nothing else aliases it; source and destination do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast::<u8>(), n);
        }
        Ok(b)
    }

    /// Zero-copy GPU view of a whole mmapped file. The returned buffer borrows
    /// the mapping: the caller must keep `map` alive as long as the buffer.
    pub fn buffer_over_mmap(&self, map: &Mmap) -> Result<Buf, GpuError> {
        let ptr = NonNull::new(map.ptr.as_ptr().cast::<c_void>()).ok_or_else(|| GpuError("null map".into()))?;
        // SAFETY: ptr is page-aligned (mmap) and valid for map_len bytes (a page
        // multiple); the mapping outlives the buffer (Weights owns both, buffer
        // field declared first so it drops first). The GPU only reads it.
        unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    map.map_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
                .ok_or_else(|| GpuError("no-copy buffer failed".into()))
        }
    }

    /// A command buffer on the main queue with a serial encoder: dispatches
    /// run in order with implicit hazard tracking.
    pub fn begin(&self) -> Result<Batch<'_>, GpuError> {
        self.begin_on(Queue::Main, false)
    }

    /// A command buffer on `queue`. With `concurrent`, dispatches may overlap
    /// unless separated by `Batch::barrier`.
    pub fn begin_on(&self, queue: Queue, concurrent: bool) -> Result<Batch<'_>, GpuError> {
        let q = match queue {
            Queue::Main => &self.queue,
            Queue::Second => &self.queue2,
        };
        let cb = q.commandBuffer().ok_or_else(|| GpuError("no command buffer".into()))?;
        let enc = if concurrent {
            cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            cb.computeCommandEncoder()
        }
        .ok_or_else(|| GpuError("no encoder".into()))?;
        Ok(Batch { cb, enc, gpu: self })
    }
}

/// Which command queue a batch goes to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Queue {
    Main,
    Second,
}

/// A committed command buffer that has not been waited on.
pub struct Pending {
    cb: CmdBuf,
}

impl Pending {
    /// Wait for completion; returns GPU execution time in seconds.
    pub fn wait(self) -> Result<f64, GpuError> {
        self.cb.waitUntilCompleted();
        if self.cb.status() != MTLCommandBufferStatus::Completed {
            let msg = self.cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(GpuError(format!("command buffer failed: {msg}")));
        }
        Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime())
    }
}

/// Copy `n` elements of `T` out of a shared buffer starting at byte `offset`.
pub fn read_buf<T: Copy + Default>(b: &Buf, offset: usize, n: usize) -> Vec<T> {
    let bytes = n * std::mem::size_of::<T>();
    assert!(offset + bytes <= b.length(), "read past buffer end");
    let mut out = vec![T::default(); n];
    // SAFETY: bounds checked above; shared storage is CPU-visible; the caller
    // only reads after the GPU work that wrote it has completed (Batch::finish
    // waits), and out is a fresh, non-overlapping allocation of `bytes` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.contents().as_ptr().cast::<u8>().add(offset), out.as_mut_ptr().cast::<u8>(), bytes);
    }
    out
}

/// Copy `data` into a shared buffer at byte `offset` (no GPU work may be using it).
pub fn write_buf<T: Copy>(b: &Buf, offset: usize, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    assert!(offset + bytes <= b.length(), "write past buffer end");
    // SAFETY: bounds checked; shared storage; the caller guarantees no in-flight
    // GPU command reads or writes this range.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast::<u8>().add(offset), bytes);
    }
}

/// One command buffer with one serial compute encoder. Dispatches run in
/// order with implicit hazard tracking between them.
pub struct Batch<'g> {
    cb: CmdBuf,
    enc: Encoder,
    gpu: &'g Gpu,
}

/// A kernel argument.
pub enum Arg<'a> {
    Buf(&'a Buf, usize),
    Bytes(&'a [u8]),
}

impl Batch<'_> {
    /// Dispatch `kernel` over `groups` threadgroups of `threads` threads each.
    pub fn dispatch(&self, kernel: &str, args: &[Arg<'_>], groups: (usize, usize, usize), threads: usize) {
        if let Some(prof) = &self.gpu.profile {
            // Profile mode: run this dispatch alone and time it.
            let one = self.gpu.begin().expect("profile command buffer");
            encode(&one.enc, self.gpu, kernel, args, groups, threads);
            let t = one.finish().expect("profile dispatch");
            let mut p = prof.borrow_mut();
            let e = p.entry(kernel.to_string()).or_insert((0.0, 0));
            e.0 += t;
            e.1 += 1;
            return;
        }
        encode(&self.enc, self.gpu, kernel, args, groups, threads);
    }

    /// In a concurrent batch: every dispatch encoded before this point
    /// completes (and its buffer writes are visible) before any dispatch
    /// encoded after it starts. Ignored by serial encoders.
    pub fn barrier(&self) {
        self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Commit and wait; returns GPU execution time in seconds.
    pub fn finish(self) -> Result<f64, GpuError> {
        self.commit().wait()
    }

    /// Commit without waiting. Buffers used by the batch must stay alive
    /// until `Pending::wait` returns.
    pub fn commit(self) -> Pending {
        self.enc.endEncoding();
        self.cb.commit();
        Pending { cb: self.cb }
    }
}

fn encode(enc: &Encoder, gpu: &Gpu, kernel: &str, args: &[Arg<'_>], groups: (usize, usize, usize), threads: usize) {
    let pso = gpu.psos.get(kernel).unwrap_or_else(|| panic!("kernel {kernel} not built"));
    enc.setComputePipelineState(pso);
    for (i, a) in args.iter().enumerate() {
        match a {
            // SAFETY: command buffers made by `commandBuffer` retain every buffer
            // bound to them until they complete, so the buffer outlives the GPU
            // work even when the caller drops it after `commit`; offset is
            // within the buffer (kernels index relative to it).
            Arg::Buf(b, off) => unsafe { enc.setBuffer_offset_atIndex(Some(b), *off, i) },
            Arg::Bytes(v) => {
                let p = NonNull::new(v.as_ptr().cast_mut().cast::<c_void>()).expect("non-null slice");
                // SAFETY: Metal copies the bytes during this call; len is the slice length (<4 KiB by use).
                unsafe { enc.setBytes_length_atIndex(p, v.len(), i) }
            }
        }
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: groups.0, height: groups.1, depth: groups.2 },
        MTLSize { width: threads, height: 1, depth: 1 },
    );
}

/// View a plain-old-data value as bytes for `Arg::Bytes`.
pub fn pod_bytes<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: T is Copy plain data passed to the GPU by value; reading its
    // bytes (including any padding, which kernels ignore) is sound for
    // the #[repr(C)] integer/float structs used here.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}
