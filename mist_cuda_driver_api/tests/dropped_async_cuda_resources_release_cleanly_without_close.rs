use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[test]
fn dropped_async_cuda_resources_release_cleanly_without_close() {
    {
        let device = CudaDevice::open_only_visible().unwrap();
        let stream = CudaStream::new(&device).unwrap();
        let event = CudaEvent::new(&device).unwrap();
        let host = CudaPinnedHostAllocation::new(&device, NonZeroUsize::new(16).unwrap()).unwrap();

        stream.begin_capture(&device).unwrap();
        let graph = stream.end_capture(&device).unwrap();
        let graph_exec = graph.instantiate(&device).unwrap();

        drop(graph_exec);
        drop(graph);
        drop(host);
        drop(event);
        drop(stream);
    }

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
