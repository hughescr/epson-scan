//! The only module allowed to use `unsafe`: a thin Metal wrapper over
//! objc2-metal and a read-only file mmap.
//!
//! Patterned on erisinky's `src/metal.rs` (GPL-3.0-or-later,
//! https://github.com/Eriskii/erisinky), adapted for this engine.
#![allow(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePassDescriptor, MTLComputePipelineState, MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor, MTLCounterSet, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLDispatchType, MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize, MTLStorageMode,
};

use crate::profile::{CbRecord, Level, Record, Span};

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
    /// while mapped (the model files are treated as immutable).
    pub fn open(path: &Path) -> std::io::Result<Mmap> {
        Mmap::from_file(&File::open(path)?)
    }

    /// Maps the opened file `file` read-only, as [`Mmap::open`].
    pub fn from_file(file: &File) -> std::io::Result<Mmap> {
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
        read_only_maps().push((ptr.as_ptr() as usize, map_len));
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
        // Deregistered first: once unmapped, the range may be reused by a
        // writable allocation. No buffer over this mapping is left (below).
        {
            let mut maps = read_only_maps();
            if let Some(i) = maps.iter().position(|&m| m == (self.ptr.as_ptr() as usize, self.map_len)) {
                maps.swap_remove(i);
            }
        }
        // SAFETY: unmapping exactly the region mapped in `open`. Any Metal
        // buffer wrapping it is owned by `Weights`, which drops it first.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.map_len);
        }
    }
}

/// Address ranges `(start, len)` of the live read-only mappings ([`Mmap`]).
/// [`write`] refuses a buffer whose contents overlap one (a no-copy buffer
/// over the weights), so no safe call writes through a `PROT_READ` mapping.
fn read_only_maps() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    static MAPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    MAPS.lock().unwrap_or_else(|e| e.into_inner())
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
    /// Profiling state when env OVIS_PROFILE is set (see `profile`).
    prof: Option<Arc<Prof>>,
}

/// Shared profiling state: the level, kernel names and everything recorded.
struct Prof {
    level: Level,
    seq: AtomicU64,
    /// Kernel name by pipeline address (pipelines carry no name).
    names: Mutex<HashMap<usize, String>>,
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

fn io_account(ns: &AtomicU64, bytes: &AtomicU64, count: &AtomicU64, t: std::time::Instant, n: usize) {
    ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    bytes.fetch_add(n as u64, Ordering::Relaxed);
    count.fetch_add(1, Ordering::Relaxed);
}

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

type SampleBuf = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;

/// The device's timestamp counter set, if it has one.
fn timestamp_set(dev: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
    dev.counterSets()?.iter().find(|s| s.name().to_string().eq_ignore_ascii_case("timestamp"))
}

/// Profiling state of one command buffer, shared by the buffer and its encoder.
struct CbProf {
    prof: Arc<Prof>,
    dev: Retained<ProtocolObject<dyn MTLDevice>>,
    rec: CbRecord,
    /// Kernel level: counter sample buffers and (tag, kernel) per timed dispatch.
    samples: Vec<SampleBuf>,
    timed: Vec<(&'static str, String)>,
    done: bool,
}

impl CbProf {
    fn note_dispatch(&mut self, tag: &'static str) {
        self.rec.dispatches += 1;
        if self.rec.phase == "untagged" && !tag.is_empty() {
            self.rec.phase = crate::profile::phase_of(tag);
        }
    }

    /// Fill GPU times, resolve the dispatch timestamps and store the record.
    fn finish(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>, wait_begin: f64, wait_end: f64) {
        if self.done {
            return;
        }
        self.done = true;
        let mut rec = std::mem::take(&mut self.rec);
        rec.wait_begin = wait_begin;
        rec.wait_end = wait_end;
        rec.gpu_start = cb.GPUStartTime();
        rec.gpu_end = cb.GPUEndTime();
        let timed = std::mem::take(&mut self.timed);
        let mut ticks: Vec<u64> = Vec::with_capacity(timed.len() * 2);
        for (i, sb) in self.samples.iter().enumerate() {
            let n = (timed.len() * 2 - i * SAMPLES_PER_BUF).min(SAMPLES_PER_BUF);
            // SAFETY: the range lies within the buffer's sample count; the
            // command buffer that wrote the samples has completed.
            let data = unsafe { sb.resolveCounterRange(NSRange { location: 0, length: n }) };
            let bytes = data.map(|d| d.to_vec()).unwrap_or_default();
            ticks.extend(bytes.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)));
        }
        for (i, (tag, kernel)) in timed.into_iter().enumerate() {
            if let (Some(&a), Some(&b)) = (ticks.get(2 * i), ticks.get(2 * i + 1))
                && a != u64::MAX
                && b != u64::MAX
                && b >= a
            {
                // Resolved timestamps are nanoseconds of mach uptime on Apple
                // GPUs (checked against GPUStartTime).
                rec.spans.push(Span { tag, kernel, start: a as f64 * 1e-9, end: b as f64 * 1e-9 });
            }
        }
        self.prof.rec.lock().unwrap_or_else(|e| e.into_inner()).cbs.push(rec);
    }

    fn sample_buffer(&self) -> SampleBuf {
        let desc = MTLCounterSampleBufferDescriptor::new();
        desc.setCounterSet(timestamp_set(&self.dev).as_deref());
        desc.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: a positive sample count within Metal's limit for timestamp buffers.
        unsafe { desc.setSampleCount(SAMPLES_PER_BUF) };
        self.dev.newCounterSampleBufferWithDescriptor_error(&desc).expect("profile: counter sample buffer")
    }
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
        let prof = Level::from_env("OVIS_PROFILE").map(|level| {
            IO_ON.store(true, Ordering::Relaxed);
            Arc::new(Prof { level, seq: AtomicU64::new(0), names: Mutex::new(HashMap::new()), rec: Mutex::new(Record::default()) })
        });
        if prof.as_ref().is_some_and(|p| p.level == Level::Kernel) && timestamp_set(&dev).is_none() {
            return Err("OVIS_PROFILE: the device has no timestamp counter set".into());
        }
        Ok(Gpu { dev, queue, lib, psos: Mutex::new(HashMap::new()), prof })
    }

    /// Profiling level (env OVIS_PROFILE), if profiling is on.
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
        if let Some(pr) = &self.prof {
            pr.names.lock().unwrap_or_else(|e| e.into_inner()).insert(Retained::as_ptr(&p) as *const c_void as usize, name.to_string());
        }
        p
    }

    /// Shared-storage buffer of `len` bytes, zero-filled by Metal.
    /// Panics if Metal refuses the allocation; see [`Gpu::try_buffer`].
    pub fn buffer(&self, len: usize) -> Buf {
        self.try_buffer(len).expect("Metal buffer allocation failed")
    }

    /// As [`Gpu::buffer`], `None` when the length exceeds the device's
    /// largest buffer or Metal returns no buffer.
    pub fn try_buffer(&self, len: usize) -> Option<Buf> {
        if len > self.dev.maxBufferLength() {
            return None;
        }
        self.dev.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
    }

    pub fn buffer_from<T: Pod>(&self, data: &[T]) -> Buf {
        self.try_buffer_from(data).expect("Metal buffer allocation failed")
    }

    pub fn try_buffer_from<T: Pod>(&self, data: &[T]) -> Option<Buf> {
        let b = self.try_buffer(std::mem::size_of_val(data))?;
        write(&b, 0, data);
        Some(b)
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
        let created = self.prof.as_ref().map(|_| host_now());
        // Retained references: buffers stay alive for the command buffer's life
        // without extra bookkeeping; the cost is negligible at our dispatch counts.
        let cb = self.queue.commandBuffer().expect("command buffer");
        let prof = self.prof.as_ref().zip(created).map(|(p, created)| {
            let rec = CbRecord { seq: p.seq.fetch_add(1, Ordering::Relaxed) as usize, phase: "untagged", created, ..CbRecord::default() };
            Rc::new(RefCell::new(CbProf { prof: Arc::clone(p), dev: self.dev.clone(), rec, samples: Vec::new(), timed: Vec::new(), done: false }))
        });
        Cmd { cb, prof }
    }
}

/// Length of a buffer in bytes.
pub fn len(buf: &Buf) -> usize {
    buf.length()
}

/// Copies `data` into `buf` at element offset `off`. Panics past the end of
/// `buf` or if `buf` wraps a read-only mapping ([`Gpu::buffer_nocopy`]).
pub fn write<T: Pod>(buf: &Buf, off: usize, data: &[T]) {
    let n = std::mem::size_of_val(data);
    let start = off * std::mem::size_of::<T>();
    assert!(start.checked_add(n).is_some_and(|e| e <= buf.length()), "write past end of buffer");
    let dst = buf.contents().as_ptr().cast::<u8>();
    let (lo, hi) = (dst as usize, dst as usize + buf.length());
    assert!(!read_only_maps().iter().any(|&(s, l)| lo < s + l && s < hi), "write to a read-only mapping");
    let t = IO_ON.load(Ordering::Relaxed).then(std::time::Instant::now);
    // SAFETY: bounds checked above, and `buf` is not a read-only mapping;
    // shared-storage buffers expose CPU-visible contents; callers only write
    // while no command buffer uses `buf`.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst.add(start), n);
    }
    if let Some(t) = t {
        io_account(&WRITE_NS, &WRITE_BYTES, &WRITES, t, n);
    }
}

/// Reads `n` elements of `T` from `buf` starting at element offset `off`.
pub fn read<T: Pod>(buf: &Buf, off: usize, n: usize) -> Vec<T> {
    let start = off * std::mem::size_of::<T>();
    let bytes = n * std::mem::size_of::<T>();
    assert!(start + bytes <= buf.length(), "read past end of buffer");
    let t = IO_ON.load(Ordering::Relaxed).then(std::time::Instant::now);
    let mut out = vec![T::default(); n];
    // SAFETY: bounds checked above; T is Pod; callers read after the command
    // buffer that wrote `buf` completed.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents().as_ptr().cast::<u8>().add(start), out.as_mut_ptr().cast::<u8>(), bytes);
    }
    if let Some(t) = t {
        io_account(&READ_NS, &READ_BYTES, &READS, t, bytes);
    }
    out
}

pub struct Cmd {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    prof: Option<Rc<RefCell<CbProf>>>,
}

impl Cmd {
    /// One compute encoder; dispatches run serially (each sees the previous
    /// dispatch's writes). Under kernel-level profiling each dispatch gets a
    /// pass of its own instead (same order, same results).
    pub fn encoder(&self) -> Enc {
        let kernel_level = self.prof.as_ref().is_some_and(|p| p.borrow().prof.level == Level::Kernel);
        let e = (!kernel_level).then(|| self.cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Serial).expect("compute encoder"));
        Enc { e, cb: self.cb.clone(), tag: Cell::new(""), prof: self.prof.clone() }
    }

    pub fn commit(&self) {
        if let Some(p) = &self.prof {
            p.borrow_mut().rec.committed = host_now();
        }
        self.cb.commit();
    }

    /// Waits and returns GPU execution time in seconds.
    pub fn wait(&self) -> Result<f64, String> {
        let wait_begin = self.prof.as_ref().map(|_| host_now());
        self.cb.waitUntilCompleted();
        if let (Some(p), Some(w0)) = (&self.prof, wait_begin) {
            p.borrow_mut().finish(&self.cb, w0, host_now());
        }
        if self.cb.status() == MTLCommandBufferStatus::Error {
            let msg = self.cb.error().map(|e| e.localizedDescription().to_string());
            return Err(format!("command buffer failed: {msg:?}"));
        }
        Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime())
    }
}

pub struct Enc {
    /// None under kernel-level profiling (one pass per dispatch).
    e: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// Profiling class (`phase.class`) of the dispatches that follow.
    tag: Cell<&'static str>,
    prof: Option<Rc<RefCell<CbProf>>>,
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

fn encode<P: Copy>(e: &ProtocolObject<dyn MTLComputeCommandEncoder>, pso: &Pso, bufs: &[Arg<'_>], params: &P, groups: (usize, usize, usize), threads: usize) {
    e.setComputePipelineState(pso);
    for (i, a) in bufs.iter().enumerate() {
        assert!(a.off < a.buf.length(), "binding offset past end of buffer");
        // SAFETY: buffer retained by the encoder (retained-reference command
        // buffer); offset bounds-checked above; index is small and in range
        // (kernels declare ≤ 31 buffer arguments).
        unsafe { e.setBuffer_offset_atIndex(Some(a.buf), a.off, i) };
    }
    let p = NonNull::from(params).cast::<c_void>();
    // SAFETY: `params` is a valid, initialised value of size_of::<P>()
    // bytes; Metal copies it during the call.
    unsafe { e.setBytes_length_atIndex(p, std::mem::size_of::<P>(), bufs.len()) };
    e.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width: groups.0, height: groups.1, depth: groups.2 },
        MTLSize { width: threads, height: 1, depth: 1 },
    );
}

impl Enc {
    /// Profiling class (`phase.class`) of the dispatches that follow; a
    /// static string, recorded only while profiling.
    pub fn tag(&self, tag: &'static str) {
        self.tag.set(tag);
    }

    /// Encodes one dispatch: `bufs` bound at indices 0.., then `params` (a
    /// `#[repr(C)]` struct matching the kernel's `constant` argument) bound
    /// at index `bufs.len()`.
    pub fn dispatch<P: Copy>(&self, pso: &Pso, bufs: &[Arg<'_>], params: &P, groups: (usize, usize, usize), threads: usize) {
        if let Some(e) = &self.e {
            if let Some(p) = &self.prof {
                p.borrow_mut().note_dispatch(self.tag.get());
            }
            encode(e, pso, bufs, params, groups, threads);
            return;
        }
        // Kernel-level profiling: this dispatch alone in a pass with start
        // and end timestamps (Apple GPUs sample only at pass boundaries).
        let p = self.prof.as_ref().expect("an encoder or kernel-level profiling");
        let mut p = p.borrow_mut();
        p.note_dispatch(self.tag.get());
        let i = p.timed.len();
        if i * 2 / SAMPLES_PER_BUF >= p.samples.len() {
            let sb = p.sample_buffer();
            p.samples.push(sb);
        }
        let desc = MTLComputePassDescriptor::computePassDescriptor();
        desc.setDispatchType(MTLDispatchType::Serial);
        // SAFETY: attachment index 0 exists on every pass descriptor; the
        // sample indices lie inside the buffer (SAMPLES_PER_BUF is even).
        unsafe {
            let att = desc.sampleBufferAttachments().objectAtIndexedSubscript(0);
            att.setSampleBuffer(Some(&p.samples[i * 2 / SAMPLES_PER_BUF]));
            att.setStartOfEncoderSampleIndex(i * 2 % SAMPLES_PER_BUF);
            att.setEndOfEncoderSampleIndex(i * 2 % SAMPLES_PER_BUF + 1);
        }
        let e = self.cb.computeCommandEncoderWithDescriptor(&desc).expect("profile: compute pass");
        encode(&e, pso, bufs, params, groups, threads);
        e.endEncoding();
        let name = p.prof.names.lock().unwrap_or_else(|e| e.into_inner()).get(&(Retained::as_ptr(pso) as *const c_void as usize)).cloned();
        let tag = self.tag.get();
        p.timed.push((tag, name.unwrap_or_else(|| "?".into())));
    }

    pub fn barrier(&self) {
        if let Some(e) = &self.e {
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    pub fn end(self) {
        if let Some(e) = &self.e {
            e.endEncoding();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `write` refuses a no-copy buffer over a read-only mapping (it would
    /// fault, and alias `Mmap::bytes`) and still writes an ordinary buffer.
    #[test]
    fn write_refuses_read_only_mapping() {
        let path = std::env::temp_dir().join(format!("ovis-sys-ro-{}", std::process::id()));
        std::fs::write(&path, [7u8; 100]).unwrap();
        let m = Mmap::open(&path).unwrap();
        let gpu = Gpu::new("kernel void k() {}").unwrap();
        let ro = gpu.buffer_nocopy(&m);
        let rw = gpu.buffer(64);
        write(&rw, 0, &[1u8; 64]);
        assert_eq!(read::<u8>(&rw, 63, 1), vec![1]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| write(&ro, 0, &[1u8])));
        assert!(r.is_err(), "write to the read-only mapping was accepted");
        assert_eq!(m.bytes()[0], 7);
        drop(ro);
        drop(m);
        std::fs::remove_file(&path).unwrap();
    }
}
