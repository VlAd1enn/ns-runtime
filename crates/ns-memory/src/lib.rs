//! Memory management subsystem for Neural Systems Runtime (`ns-memory`).
//!
//! Provides:
//! - Cache-line aligned heap buffers (`AlignedBuffer`, 64-byte default alignment) with explicit OOM errors
//! - Read-only cross-platform memory-mapped files (`MmapFile`) for zero-copy weight loading
//! - Reusable bump scratch arenas (`ScratchArena`) and pooled buffers (`BufferPool`)
//! - Categorized memory accounting (`MemoryTracker`) and OS peak RSS reporting (`process_memory_info`)

pub mod aligned;
pub mod arena;
pub mod mmap;
pub mod planner;
pub mod pool;
pub mod tracker;

pub use aligned::{AlignedBuffer, CACHE_LINE_ALIGN};
pub use arena::ScratchArena;
pub use mmap::MmapFile;
pub use planner::{
    AllocationPlan, AttentionPoolPlan, InferenceAllocationPlan, MemoryBudget, MemoryPlanner,
    MemoryTelemetry, PrefillAllocationPlan, TransformerMemorySpec,
};
pub use pool::{BufferLease, BufferPool, BufferPoolStats};
pub use tracker::{
    MemoryAccountingError, MemoryCategory, MemorySnapshot, MemoryTracker, ProcessMemoryInfo,
    process_memory_info,
};
