use nc_core::DeviceError;
use nc_runtime::backends::validate_model_request;
use nc_runtime::{BackendKind, Error, Model, RuntimeConfig};

fn load_error(backend: BackendKind, gpu_layers: Option<usize>) -> Error {
    // A real model entry point but no model to open. Only an admission error
    // can satisfy the test, not a file-not-found or format failure.
    match Model::load(
        "",
        RuntimeConfig {
            backend,
            gpu_layers,
            ..RuntimeConfig::default()
        },
    ) {
        Ok(_) => panic!("a model cannot load from an empty path"),
        Err(e) => e,
    }
}

#[test]
fn explicit_zero_layer_cuda_is_rejected_before_weights_or_driver() {
    assert!(matches!(
        load_error(BackendKind::Cuda, Some(0)),
        Error::InvalidConfig(ref reason) if reason.contains("at least one GPU layer")
    ));
    assert!(validate_model_request(BackendKind::Auto, Some(0)).is_ok());
}

#[test]
fn unimplemented_model_backend_is_rejected_before_weights() {
    assert!(matches!(
        load_error(BackendKind::Wgpu, None),
        Error::Device(DeviceError::Unavailable(ref reason)) if reason.contains("wgpu")
    ));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cpu_only_model_runtime_refuses_cuda_without_probing_or_loading() {
    assert!(matches!(
        load_error(BackendKind::Cuda, Some(1)),
        Error::Device(DeviceError::Unavailable(ref reason)) if reason.contains("CPU-only")
    ));
}
