//! The only module with `unsafe`: a read-only file mmap and a thin Metal
//! compute wrapper over objc2-metal. Everything above this module is safe Rust.
//!
//! Wrapper shape follows erisinky's `metal.rs` (GPL-3.0-or-later,
//! https://github.com/Eriskii/erisinky): one device, command queues (a main
//! and a second one), pipelines by kernel name, buffers in shared storage,
//! zero-copy weight buffer over mmap.

use crate::profile::{CbRecord, Level, Record, Span};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLComputePipelineState, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSet, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize, MTLStorageMode,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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
        Mmap::from_file(&File::open(path)?)
    }

    /// Maps the opened file `file` read-only (the mapping outlives the
    /// descriptor's use here).
    pub fn from_file(file: &File) -> std::io::Result<Mmap> {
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
    /// Profiling state when env PADDLE_PROFILE is set (see `profile`).
    prof: Option<Arc<Prof>>,
}

/// Shared profiling state: the level and everything recorded so far.
struct Prof {
    level: Level,
    /// Seconds per GPU timestamp tick.
    tick_s: f64,
    seq: AtomicU64,
    rec: Mutex<Record>,
}

/// CPU readback/upload accounting, on only while profiling (one relaxed
/// load per copy when off).
static IO_ON: AtomicBool = AtomicBool::new(false);
static READ_NS: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static READS: AtomicU64 = AtomicU64::new(0);
static WRITE_NS: AtomicU64 = AtomicU64::new(0);
static WRITE_BYTES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);

/// Host time in seconds on the clock of `GPUStartTime` (mach uptime).
fn host_now() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: ts is a valid, writable timespec; CLOCK_UPTIME_RAW is a valid
    // clock id on macOS (mach_absolute_time in nanoseconds).
    unsafe {
        libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts);
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// Samples per counter sample buffer (two per timed dispatch).
const SAMPLES_PER_BUF: usize = 1024;

/// Profiling state of one command buffer.
struct CbProf {
    prof: Arc<Prof>,
    rec: CbRecord,
    /// Kernel level: counter sample buffers and (tag, kernel) per timed dispatch.
    samples: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    timed: Vec<(&'static str, String)>,
}

impl CbProf {
    /// Fill GPU times, resolve the dispatch timestamps and store the record.
    fn finish(mut self, cb: &CmdBuf, wait_begin: f64, wait_end: f64) {
        self.rec.wait_begin = wait_begin;
        self.rec.wait_end = wait_end;
        self.rec.gpu_start = cb.GPUStartTime();
        self.rec.gpu_end = cb.GPUEndTime();
        let mut ticks: Vec<u64> = Vec::with_capacity(self.timed.len() * 2);
        for (i, sb) in self.samples.iter().enumerate() {
            let n = (self.timed.len() * 2 - i * SAMPLES_PER_BUF).min(SAMPLES_PER_BUF);
            // SAFETY: the range lies within the buffer's sample count; the
            // command buffer that wrote the samples has completed.
            let data = unsafe { sb.resolveCounterRange(NSRange { location: 0, length: n }) };
            let bytes = data.map(|d| d.to_vec()).unwrap_or_default();
            ticks.extend(bytes.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)));
        }
        for (i, (tag, kernel)) in self.timed.drain(..).enumerate() {
            let (a, b) = (ticks.get(2 * i).copied(), ticks.get(2 * i + 1).copied());
            if let (Some(a), Some(b)) = (a, b)
                && a != u64::MAX
                && b != u64::MAX
                && b >= a
            {
                let t = self.prof.tick_s;
                self.rec.spans.push(Span { tag, kernel, start: a as f64 * t, end: b as f64 * t });
            }
        }
        self.prof.rec.lock().unwrap_or_else(|e| e.into_inner()).cbs.push(self.rec);
    }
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
        let prof = Level::from_env("PADDLE_PROFILE").map(|level| {
            IO_ON.store(true, Ordering::Relaxed);
            // Resolved MTLCounterSampleBuffer timestamps are nanoseconds of
            // mach uptime on Apple GPUs (checked against GPUStartTime; the
            // 24 MHz `queryTimestampFrequency` is for Metal 4 counter heaps).
            Arc::new(Prof { level, tick_s: 1e-9, seq: AtomicU64::new(0), rec: Mutex::new(Record::default()) })
        });
        if prof.as_ref().is_some_and(|p| p.level == Level::Kernel) && timestamp_set(&dev).is_none() {
            return Err(GpuError("PADDLE_PROFILE: the device has no timestamp counter set".into()));
        }
        Ok(Gpu { dev, queue, queue2, psos, prof })
    }

    /// Profiling level (env PADDLE_PROFILE), if profiling is on.
    pub fn profile_level(&self) -> Option<Level> {
        self.prof.as_ref().map(|p| p.level)
    }

    /// Everything recorded since the last call (`None` when profiling is off).
    pub fn take_profile(&self) -> Option<Record> {
        let p = self.prof.as_ref()?;
        let mut r = std::mem::take(&mut *p.rec.lock().unwrap_or_else(|e| e.into_inner()));
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
        r.readback_s = take(&READ_NS) as f64 * 1e-9;
        r.readback_bytes = take(&READ_BYTES);
        r.readbacks = take(&READS);
        r.upload_s = take(&WRITE_NS) as f64 * 1e-9;
        r.upload_bytes = take(&WRITE_BYTES);
        r.uploads = take(&WRITES);
        Some(r)
    }

    /// A counter sample buffer of `SAMPLES_PER_BUF` timestamps (kernel level).
    fn sample_buffer(&self) -> Retained<ProtocolObject<dyn MTLCounterSampleBuffer>> {
        let desc = MTLCounterSampleBufferDescriptor::new();
        desc.setCounterSet(timestamp_set(&self.dev).as_deref());
        desc.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: a positive sample count within Metal's limit for timestamp buffers.
        unsafe { desc.setSampleCount(SAMPLES_PER_BUF) };
        self.dev.newCounterSampleBufferWithDescriptor_error(&desc).expect("profile: counter sample buffer")
    }

    pub fn buffer(&self, len: usize) -> Result<Buf, GpuError> {
        self.dev
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| GpuError(format!("alloc {len} bytes failed")))
    }

    pub fn buffer_from<T: Copy>(&self, data: &[T]) -> Result<Buf, GpuError> {
        let n = std::mem::size_of_val(data);
        let t = IO_ON.load(Ordering::Relaxed).then(std::time::Instant::now);
        let b = self.buffer(n)?;
        // SAFETY: b has at least n bytes of CPU-visible shared storage, freshly
        // allocated so nothing else aliases it; source and destination do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast::<u8>(), n);
        }
        if let Some(t) = t {
            io_account(&WRITE_NS, &WRITE_BYTES, &WRITES, t, n);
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
        let created = self.prof.as_ref().map(|_| host_now());
        let cb = q.commandBuffer().ok_or_else(|| GpuError("no command buffer".into()))?;
        let kernel_level = self.prof.as_ref().is_some_and(|p| p.level == Level::Kernel);
        // Kernel-level profiling opens one pass per dispatch instead.
        let enc = if kernel_level {
            None
        } else {
            Some(
                if concurrent {
                    cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                } else {
                    cb.computeCommandEncoder()
                }
                .ok_or_else(|| GpuError("no encoder".into()))?,
            )
        };
        let prof = self.prof.as_ref().zip(created).map(|(p, created)| {
            let rec = CbRecord {
                seq: p.seq.fetch_add(1, Ordering::Relaxed) as usize,
                queue: u8::from(queue == Queue::Second),
                phase: "untagged",
                created,
                ..CbRecord::default()
            };
            RefCell::new(CbProf { prof: Arc::clone(p), rec, samples: Vec::new(), timed: Vec::new() })
        });
        Ok(Batch { cb, enc, gpu: self, tag: Cell::new(""), prof })
    }
}

/// The device's timestamp counter set, if it has one.
fn timestamp_set(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    dev.counterSets()?.iter().find(|s| s.name().to_string().eq_ignore_ascii_case("timestamp"))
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
    prof: Option<CbProf>,
}

impl Pending {
    /// Wait for completion; returns GPU execution time in seconds.
    pub fn wait(self) -> Result<f64, GpuError> {
        let wait_begin = self.prof.as_ref().map(|_| host_now());
        self.cb.waitUntilCompleted();
        if let (Some(p), Some(w0)) = (self.prof, wait_begin) {
            p.finish(&self.cb, w0, host_now());
        }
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
    let t = IO_ON.load(Ordering::Relaxed).then(std::time::Instant::now);
    let mut out = vec![T::default(); n];
    // SAFETY: bounds checked above; shared storage is CPU-visible; the caller
    // only reads after the GPU work that wrote it has completed (Batch::finish
    // waits), and out is a fresh, non-overlapping allocation of `bytes` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.contents().as_ptr().cast::<u8>().add(offset), out.as_mut_ptr().cast::<u8>(), bytes);
    }
    if let Some(t) = t {
        io_account(&READ_NS, &READ_BYTES, &READS, t, bytes);
    }
    out
}

fn io_account(ns: &AtomicU64, bytes: &AtomicU64, count: &AtomicU64, t: std::time::Instant, n: usize) {
    ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    bytes.fetch_add(n as u64, Ordering::Relaxed);
    count.fetch_add(1, Ordering::Relaxed);
}

/// Copy `data` into a shared buffer at byte `offset` (no GPU work may be using it).
pub fn write_buf<T: Copy>(b: &Buf, offset: usize, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    assert!(offset + bytes <= b.length(), "write past buffer end");
    let t = IO_ON.load(Ordering::Relaxed).then(std::time::Instant::now);
    // SAFETY: bounds checked; shared storage; the caller guarantees no in-flight
    // GPU command reads or writes this range.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().as_ptr().cast::<u8>().add(offset), bytes);
    }
    if let Some(t) = t {
        io_account(&WRITE_NS, &WRITE_BYTES, &WRITES, t, bytes);
    }
}

/// One command buffer with one compute encoder: serial (dispatches run in
/// order with implicit hazard tracking between them) or, from `begin_on`
/// with `concurrent`, concurrent (see `Batch::barrier`).
pub struct Batch<'g> {
    cb: CmdBuf,
    /// None under kernel-level profiling (one pass per dispatch).
    enc: Option<Encoder>,
    gpu: &'g Gpu,
    /// Profiling class of the next dispatches (`phase.class`).
    tag: Cell<&'static str>,
    prof: Option<RefCell<CbProf>>,
}

/// A kernel argument.
pub enum Arg<'a> {
    Buf(&'a Buf, usize),
    Bytes(&'a [u8]),
}

impl Batch<'_> {
    /// Profiling class (`phase.class`) of the dispatches that follow; a
    /// static string, recorded only while profiling.
    pub fn tag(&self, tag: &'static str) {
        self.tag.set(tag);
    }

    /// Dispatch `kernel` over `groups` threadgroups of `threads` threads each.
    pub fn dispatch(&self, kernel: &str, args: &[Arg<'_>], groups: (usize, usize, usize), threads: usize) {
        if let Some(enc) = &self.enc {
            if let Some(p) = &self.prof {
                self.note_dispatch(&mut p.borrow_mut());
            }
            encode(enc, self.gpu, kernel, args, groups, threads);
            return;
        }
        // Kernel-level profiling: this dispatch alone in a pass with start
        // and end timestamps (Apple GPUs sample only at pass boundaries).
        let p = self.prof.as_ref().expect("an encoder or kernel-level profiling");
        let mut p = p.borrow_mut();
        self.note_dispatch(&mut p);
        let i = p.timed.len();
        if i * 2 / SAMPLES_PER_BUF >= p.samples.len() {
            p.samples.push(self.gpu.sample_buffer());
        }
        let sb = &p.samples[i * 2 / SAMPLES_PER_BUF];
        let desc = MTLComputePassDescriptor::computePassDescriptor();
        desc.setDispatchType(MTLDispatchType::Serial);
        // SAFETY: attachment index 0 exists on every pass descriptor; the
        // sample indices lie inside the buffer (SAMPLES_PER_BUF is even).
        unsafe {
            let att = desc.sampleBufferAttachments().objectAtIndexedSubscript(0);
            att.setSampleBuffer(Some(sb));
            att.setStartOfEncoderSampleIndex(i * 2 % SAMPLES_PER_BUF);
            att.setEndOfEncoderSampleIndex(i * 2 % SAMPLES_PER_BUF + 1);
        }
        let enc = self.cb.computeCommandEncoderWithDescriptor(&desc).expect("profile: compute pass");
        encode(&enc, self.gpu, kernel, args, groups, threads);
        enc.endEncoding();
        p.timed.push((self.tag.get(), kernel.to_string()));
    }

    fn note_dispatch(&self, p: &mut CbProf) {
        p.rec.dispatches += 1;
        let tag = self.tag.get();
        if p.rec.phase == "untagged" && !tag.is_empty() {
            p.rec.phase = crate::profile::phase_of(tag);
        }
    }

    /// In a concurrent batch: every dispatch encoded before this point
    /// completes (and its buffer writes are visible) before any dispatch
    /// encoded after it starts. Ignored by serial encoders (and between the
    /// one-dispatch passes of kernel-level profiling, which run in order).
    pub fn barrier(&self) {
        if let Some(enc) = &self.enc {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    /// Commit and wait; returns GPU execution time in seconds.
    pub fn finish(self) -> Result<f64, GpuError> {
        self.commit().wait()
    }

    /// Commit without waiting. Buffers used by the batch must stay alive
    /// until `Pending::wait` returns.
    pub fn commit(self) -> Pending {
        if let Some(enc) = &self.enc {
            enc.endEncoding();
        }
        let prof = self.prof.map(|p| {
            let mut p = p.into_inner();
            p.rec.committed = host_now();
            p
        });
        self.cb.commit();
        Pending { cb: self.cb, prof }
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
