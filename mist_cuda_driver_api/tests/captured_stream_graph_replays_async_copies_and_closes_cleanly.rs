use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[test]
fn captured_stream_graph_replays_async_copies_and_closes_cleanly() {
    let device = CudaDevice::open_only_visible().unwrap();
    let byte_count = NonZeroUsize::new(32).unwrap();
    let mut source_host = CudaPinnedHostAllocation::new(&device, byte_count).unwrap();
    let mut destination_host = CudaPinnedHostAllocation::new(&device, byte_count).unwrap();
    let device_buffer = device.allocate_memory(byte_count.get()).unwrap();
    let stream = CudaStream::new(&device).unwrap();

    stream.begin_capture(&device).unwrap();
    stream
        .copy_pinned_host_to_device_async(
            &device,
            &source_host,
            0,
            &device_buffer,
            0,
            byte_count.get(),
        )
        .unwrap();
    stream
        .copy_device_to_pinned_host_async(
            &device,
            &device_buffer,
            0,
            &mut destination_host,
            0,
            byte_count.get(),
        )
        .unwrap();
    let graph = stream.end_capture(&device).unwrap();
    let graph_exec = graph.instantiate(&device).unwrap();

    source_host.as_mut_slice().fill(0xA5);
    destination_host.as_mut_slice().fill(0);

    stream.launch_graph(&device, &graph_exec).unwrap();
    stream.synchronize(&device).unwrap();

    assert_eq!(destination_host.as_slice(), &[0xA5; 32]);

    graph_exec.destroy(&device).unwrap();
    graph.destroy(&device).unwrap();
    stream.destroy(&device).unwrap();
    destination_host.free(&device).unwrap();
    source_host.free(&device).unwrap();
    device.free_memory(device_buffer).unwrap();
    device.close().unwrap();

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
