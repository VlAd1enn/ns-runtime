//! Device-only fixtures: use `--ignored --test-threads=1` under the GPU guard.
//! A requested run without a working CUDA device must fail, not report a false pass.

use ns_core::DeviceError;
use ns_cuda::{CudaAllocator, CudaContext, CudaDevice, CudaMemoryPool, CudaStream};
use std::sync::{Arc, Barrier};

fn context() -> CudaContext {
    CudaContext::new(CudaDevice::new(0).expect("CUDA device 0 required")).expect("CUDA context")
}

#[test]
#[ignore = "requires exclusive CUDA hardware lane"]
fn concurrent_live_device_allocations_respect_budget_then_release() {
    let alloc = CudaAllocator::new(context(), Some(4096));
    let start = Barrier::new(8);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    alloc.alloc(4096)
                })
            })
            .collect();
        let allocations: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(allocations.iter().filter(|v| v.is_ok()).count(), 1);
        assert!(
            allocations
                .iter()
                .filter_map(|v| v.as_ref().err())
                .all(|e| matches!(
                    e,
                    DeviceError::OutOfMemory {
                        requested_bytes: 4096
                    }
                ))
        );
        assert_eq!(alloc.stats().allocated_bytes, 4096);
        assert_eq!(alloc.stats().peak_bytes, 4096);
    });
    assert_eq!(alloc.stats().allocated_bytes, 0);
    drop(alloc.alloc(4096).expect("freed charge is reusable"));
}

#[test]
#[ignore = "requires exclusive CUDA hardware lane"]
fn pool_only_reuses_canonical_local_buffers_within_cap() {
    let ctx = context();
    let alloc = CudaAllocator::new(ctx.clone(), Some(4096));
    let foreign = CudaAllocator::new(ctx, Some(4096));
    let pool = CudaMemoryPool::new(Arc::clone(&alloc), 512);
    pool.release(foreign.alloc(256).unwrap());
    pool.release(alloc.alloc(300).unwrap());
    assert_eq!(pool.stats().pooled_bytes, 0);
    assert_eq!(alloc.stats().allocated_bytes, 0);
    assert_eq!(foreign.stats().allocated_bytes, 0);
    assert!(matches!(
        pool.acquire(usize::MAX),
        Err(DeviceError::OutOfMemory {
            requested_bytes: usize::MAX
        })
    ));

    let buffers: Vec<_> = (0..8).map(|_| pool.acquire(255).unwrap()).collect();
    let start = Barrier::new(buffers.len());
    std::thread::scope(|scope| {
        for b in buffers {
            let (start, pool) = (&start, &pool);
            scope.spawn(move || {
                start.wait();
                pool.release(b);
            });
        }
    });
    let stats = pool.stats();
    assert_eq!((stats.allocated_bytes, stats.pooled_bytes), (512, 512));
    pool.clear();
    assert_eq!(pool.stats().allocated_bytes, 0);
    assert_eq!(pool.stats().pooled_bytes, 0);
}

#[test]
#[ignore = "requires exclusive CUDA hardware lane"]
fn recycled_device_buffer_can_be_used_on_an_unrelated_stream() {
    let ctx = context();
    let a = CudaStream::new(ctx.clone()).unwrap();
    let b = CudaStream::new(ctx.clone()).unwrap();
    let alloc = CudaAllocator::new(ctx, Some(3 * 4096));
    let pool = CudaMemoryPool::new(Arc::clone(&alloc), 4096);
    let mut dst = pool.acquire(4096).unwrap();
    let addr = dst.device_ptr();
    let first = alloc.upload_bytes(&[1; 4096]).unwrap();
    let second = alloc.upload_bytes(&[2; 4096]).unwrap();
    dst.copy_from_device_async(&first, 4096, &a).unwrap();
    pool.release(dst);
    let mut reused = pool.acquire(4096).unwrap();
    assert_eq!(reused.device_ptr(), addr);
    reused.copy_from_device_async(&second, 4096, &b).unwrap();
    b.synchronize().unwrap();
    a.synchronize().unwrap();
    let mut host = [0; 4096];
    reused.copy_to_host_bytes(&mut host).unwrap();
    assert_eq!(host, [2; 4096]);
}
