//! RAII CUDA Graph capture, instantiation, and single-submission replay (`nc-cuda::graph`).
//!
//! Collapses hundreds of tiny per-token kernel launches (e.g. ~290 launches/token on RustAI-100M)
//! into a single `cuGraphLaunch` driver submission, bypassing Windows WDDM per-kernel launch latency.

use std::ptr;

use nc_core::DeviceError;

use crate::context::{CudaContext, CudaStream};
use crate::driver::{
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CuGraph, CuGraphExec, CudaDriver, check_cu,
};

/// Uninstantiated captured CUDA Graph.
#[derive(Debug)]
pub struct CudaGraph {
    ctx: CudaContext,
    raw: CuGraph,
}

// SAFETY: CUDA Graph handles are opaque driver objects valid across threads with context current.
unsafe impl Send for CudaGraph {}
// SAFETY: Graph destruction and instantiation serialize via context binding.
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    /// Captures all GPU operations recorded on `stream` during `record_fn` into a [`CudaGraph`].
    ///
    /// Note: `stream` MUST be a non-null stream (`CudaStream::new`), and `record_fn` MUST NOT
    /// issue synchronous Legacy-Stream-0 copies or stream synchronizations during capture.
    /// Callers must also exclude other submitters from the capture stream until capture ends.
    pub fn capture<F>(stream: &CudaStream, record_fn: F) -> Result<Self, DeviceError>
    where
        F: FnOnce() -> Result<(), DeviceError>,
    {
        let drv = CudaDriver::load()?;
        let begin_fn = drv.cuStreamBeginCapture_v2.ok_or_else(|| {
            DeviceError::Unavailable("CUDA driver does not export cuStreamBeginCapture_v2".into())
        })?;
        let end_fn = drv.cuStreamEndCapture.ok_or_else(|| {
            DeviceError::Unavailable("CUDA driver does not export cuStreamEndCapture".into())
        })?;

        let ctx = stream.context().clone();
        ctx.make_current()?;
        // SAFETY: `stream.raw()` is a live non-null stream on `ctx`.
        check_cu(
            unsafe { begin_fn(stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )?;

        // A public caller can unwind during recording. Always pair Begin/End on
        // this thread, release any partial graph, then propagate the original panic.
        let rec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(record_fn));
        let mut raw_graph: CuGraph = ptr::null_mut();
        // SAFETY: Matches `cuStreamBeginCapture_v2` above.
        let end_rc = unsafe { end_fn(stream.raw(), &mut raw_graph) };
        let graph = if raw_graph.is_null() {
            None
        } else {
            Some(Self {
                ctx,
                raw: raw_graph,
            })
        };
        match rec_res {
            Ok(result) => result?,
            Err(payload) => std::panic::resume_unwind(payload),
        }
        check_cu(end_rc, "cuStreamEndCapture")?;
        graph.ok_or_else(|| {
            DeviceError::BackendFailure("cuStreamEndCapture produced a null graph".into())
        })
    }

    /// Instantiates this captured graph into an executable [`CudaGraphExec`].
    pub fn instantiate(&self) -> Result<CudaGraphExec, DeviceError> {
        let drv = CudaDriver::load()?;
        let inst_fn = drv.cuGraphInstantiateWithFlags.ok_or_else(|| {
            DeviceError::Unavailable(
                "CUDA driver does not export cuGraphInstantiateWithFlags".into(),
            )
        })?;
        self.ctx.make_current()?;
        let mut raw_exec: CuGraphExec = ptr::null_mut();
        // SAFETY: `self.raw` is a valid captured CUgraph and `raw_exec` is writable.
        check_cu(
            unsafe { inst_fn(&mut raw_exec, self.raw, 0) },
            "cuGraphInstantiateWithFlags",
        )?;
        Ok(CudaGraphExec {
            ctx: self.ctx.clone(),
            raw: raw_exec,
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
            && let Some(destroy_fn) = drv.cuGraphDestroy
        {
            // SAFETY: Matches `cuStreamEndCapture` in `CudaGraph::capture`.
            let _ = unsafe { destroy_fn(self.raw) };
        }
    }
}

/// Instantiated executable CUDA Graph ready for ultra-low-latency replay on a [`CudaStream`].
#[derive(Debug)]
pub struct CudaGraphExec {
    ctx: CudaContext,
    raw: CuGraphExec,
}

// SAFETY: CUDA GraphExec handles are opaque driver objects valid across threads with context current.
unsafe impl Send for CudaGraphExec {}
// SAFETY: Replay submits to a CUDA stream with context current.
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    /// Replays the entire captured kernel sequence in one driver submission on `stream`.
    pub fn launch(&self, stream: &CudaStream) -> Result<(), DeviceError> {
        let drv = CudaDriver::load()?;
        let launch_fn = drv.cuGraphLaunch.ok_or_else(|| {
            DeviceError::Unavailable("CUDA driver does not export cuGraphLaunch".into())
        })?;
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live CUgraphExec and `stream.raw()` is a live CUstream on `self.ctx`.
        check_cu(
            unsafe { launch_fn(self.raw, stream.raw()) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
            && let Some(destroy_fn) = drv.cuGraphExecDestroy
        {
            // SAFETY: Matches `cuGraphInstantiateWithFlags` in `CudaGraph::instantiate`.
            let _ = unsafe { destroy_fn(self.raw) };
        }
    }
}
