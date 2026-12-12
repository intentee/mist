use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_executable_graph::CudaExecutableGraph;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

pub fn capture_executable_graph(
    device: &CudaDevice,
    stream: &CudaStream,
    enqueue_work: impl FnOnce() -> Result<(), Qwen4CudaBackendError>,
) -> Result<CudaExecutableGraph, Qwen4CudaBackendError> {
    stream
        .begin_capture(device)
        .map_err(Qwen4CudaBackendError::CudaDriver)
        .and_then(|()| match enqueue_work() {
            Ok(()) => stream
                .end_capture(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            Err(error) => {
                let _: Result<(), CudaDriverError> = stream
                    .end_capture(device)
                    .and_then(|aborted| aborted.destroy(device));
                Err(error)
            }
        })
        .and_then(|captured| {
            captured
                .instantiate(device)
                .and_then(|executable| captured.destroy(device).map(|()| executable))
                .map_err(Qwen4CudaBackendError::CudaDriver)
        })
}
