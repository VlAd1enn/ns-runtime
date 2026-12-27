//! Comprehensive unit & concurrency tests for `nc-memory`:
//! AlignedBuffer, ScratchArena, BufferPool, MemoryTracker, and MmapFile.

use std::sync::Arc;
use std::thread;

use nc_core::DeviceError;
use nc_memory::{
    AlignedBuffer, BufferPool, CACHE_LINE_ALIGN, MemoryCategory, MemoryTracker, MmapFile,
    ScratchArena,
};

#[test]
fn aligned_buffer_custom_alignments_and_zero_length() {
    for align in [8usize, 16, 32, 64, 128, 256, 4096] {
        let buf = AlignedBuffer::alloc_zeroed_aligned(512, align).unwrap();
        assert_eq!(buf.as_bytes().as_ptr() as usize % align, 0);
        assert_eq!(buf.len(), 512);
        assert!(buf.as_bytes().iter().all(|&b| b == 0));
    }

    let empty = AlignedBuffer::alloc_zeroed(0).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.as_f32_slice().unwrap().len(), 0);

    // Non-multiple-of-4 f32 slice rejected
    let odd = AlignedBuffer::alloc_zeroed(7).unwrap();
    assert!(odd.as_f32_slice().is_err());

    // Non-power-of-two alignment rejected
    assert!(matches!(
        AlignedBuffer::alloc_zeroed_aligned(64, 24),
        Err(DeviceError::InvalidAlignment(24))
    ));
}

#[test]
fn scratch_arena_alignment_exhaustion_and_reset() {
    let mut arena = ScratchArena::with_capacity(256).unwrap();
    assert_eq!(arena.capacity(), 256);

    let a = arena.alloc_bytes(13, 16).unwrap();
    assert_eq!(a.len(), 13);
    let b = arena.alloc_f32(16).unwrap();
    assert_eq!(b.as_ptr() as usize % CACHE_LINE_ALIGN, 0);
    assert_eq!(b.len(), 16);

    // Exceeding capacity returns clean OOM without corrupting cursor
    let used_before = arena.used();
    assert!(matches!(
        arena.alloc_bytes(512, 64),
        Err(DeviceError::OutOfMemory { .. })
    ));
    assert_eq!(arena.used(), used_before);

    // Invalid alignment > CACHE_LINE_ALIGN rejected
    assert!(arena.alloc_bytes(8, 128).is_err());

    arena.reset();
    assert_eq!(arena.used(), 0);
    assert!(arena.high_water_mark() >= used_before);
}

#[test]
fn buffer_pool_reuses_and_respects_cache_limit() {
    let pool = BufferPool::new(2);
    let mut b1 = pool.acquire(128).unwrap();
    b1.as_bytes_mut().fill(0xAA);
    let ptr1 = b1.as_bytes().as_ptr() as usize;
    pool.release(b1);
    assert_eq!(pool.cached_count(), 1);

    // Re-acquiring <= 128 must reuse same buffer AND zero it!
    let b2 = pool.acquire(64).unwrap();
    assert_eq!(b2.as_bytes().as_ptr() as usize, ptr1);
    assert!(b2.as_bytes()[..64].iter().all(|&x| x == 0));

    // Releasing more than max_cached drops extras cleanly
    let b3 = pool.acquire(64).unwrap();
    let b4 = pool.acquire(64).unwrap();
    pool.release(b2);
    pool.release(b3);
    pool.release(b4);
    assert_eq!(pool.cached_count(), 2);
}

#[test]
fn memory_tracker_concurrent_accounting_and_peak() {
    let tracker = Arc::new(MemoryTracker::new());
    let mut handles = Vec::new();
    for _ in 0..8 {
        let t = Arc::clone(&tracker);
        handles.push(thread::spawn(move || {
            for _ in 0..50 {
                t.record_alloc(MemoryCategory::Workspace, 1024);
                t.record_alloc(MemoryCategory::KvCache, 2048);
                t.record_free(MemoryCategory::Workspace, 1024);
                t.record_free(MemoryCategory::KvCache, 2048);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let snap = tracker.snapshot();
    assert_eq!(snap.workspace_bytes, 0);
    assert_eq!(snap.kv_cache_bytes, 0);
    assert_eq!(snap.total_live_bytes, 0);
    assert!(snap.peak_live_bytes >= 3072);
}

#[test]
fn mmap_file_errors_and_alignment_checks() {
    assert!(MmapFile::open("nonexistent_file_nc_runtime_test.bin").is_err());

    let path = std::env::temp_dir().join(format!("nc_mmap_edge_{}.bin", std::process::id()));
    std::fs::write(&path, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let mm = MmapFile::open(&path).unwrap();
    assert_eq!(mm.len(), 8);
    // Offset 1 is not 4-byte aligned -> must return None
    assert!(mm.f32_slice_if_aligned(1, 1).is_none());
    // Out of bounds count -> None
    assert!(mm.f32_slice_if_aligned(0, 3).is_none());
    // Offset 0, count 2 -> Some
    assert_eq!(mm.f32_slice_if_aligned(0, 2).unwrap().len(), 2);
    drop(mm);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn empty_scratch_arena_typed_allocation_is_aligned() {
    let mut arena = ScratchArena::with_capacity(0).unwrap();
    let slice = arena.alloc_f32(0).unwrap();
    assert!(slice.is_empty());
    assert_eq!((slice.as_ptr() as usize) % CACHE_LINE_ALIGN, 0);
    assert_eq!(arena.used(), 0);
    assert_eq!(arena.high_water_mark(), 0);
}

#[test]
fn pool_bounds_idle_bytes_and_clears_the_entire_best_fit() {
    let pool = BufferPool::with_limits(8, 320);
    let mut large = pool.acquire(192).unwrap();
    large.as_bytes_mut().fill(0x55);
    let mut small = pool.acquire(128).unwrap();
    small.as_bytes_mut().fill(0xaa);
    let small_ptr = small.as_bytes().as_ptr();
    pool.release(large);
    pool.release(small);
    pool.release(AlignedBuffer::alloc_zeroed(1).unwrap());
    assert_eq!((pool.cached_count(), pool.cached_bytes()), (2, 320));

    let b = pool.acquire(64).unwrap();
    assert_eq!(b.as_bytes().as_ptr(), small_ptr);
    assert_eq!(b.len(), 128);
    assert!(b.as_bytes().iter().all(|byte| *byte == 0));
    assert_eq!((pool.cached_count(), pool.cached_bytes()), (1, 192));
}

#[test]
fn pool_drops_under_aligned_and_oversized_buffers() {
    let pool = BufferPool::with_limits(10, 64);
    pool.release(AlignedBuffer::alloc_zeroed_aligned(8, 1).unwrap());
    pool.release(AlignedBuffer::alloc_zeroed(128).unwrap());
    assert_eq!((pool.cached_count(), pool.cached_bytes()), (0, 0));
    let b = pool.acquire(8).unwrap();
    assert!(b.align() >= CACHE_LINE_ALIGN);
}
