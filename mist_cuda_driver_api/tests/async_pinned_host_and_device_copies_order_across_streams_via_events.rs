use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[test]
fn async_pinned_host_and_device_copies_order_across_streams_via_events() {
    let device = CudaDevice::open_only_visible().unwrap();
    let byte_count = NonZeroUsize::new(64).unwrap();
    let mut source_host = CudaPinnedHostAllocation::new(&device, byte_count).unwrap();
    let mut destination_host = CudaPinnedHostAllocation::new(&device, byte_count).unwrap();
    let source_device = device.allocate_memory(byte_count.get()).unwrap();
    let destination_device = device.allocate_memory(byte_count.get()).unwrap();
    let transfer_stream = CudaStream::new(&device).unwrap();
    let compute_stream = CudaStream::new(&device).unwrap();
    let uploaded_event = CudaEvent::new(&device).unwrap();
    let downloaded_event = CudaEvent::new(&device).unwrap();

    assert_eq!(source_host.byte_count(), byte_count.get());

    for (index, byte) in source_host.as_mut_slice().iter_mut().enumerate() {
        *byte = u8::try_from(index.wrapping_mul(3).wrapping_add(7) & 0xFF).unwrap();
    }
    destination_host.as_mut_slice().fill(0);

    transfer_stream
        .copy_pinned_host_to_device_async(
            &device,
            &source_host,
            0,
            &source_device,
            0,
            byte_count.get(),
        )
        .unwrap();
    transfer_stream
        .record_event(&device, &uploaded_event)
        .unwrap();
    compute_stream.wait_event(&device, &uploaded_event).unwrap();
    compute_stream
        .copy_device_to_device_async(&device, &source_device, &destination_device)
        .unwrap();
    compute_stream
        .copy_device_to_pinned_host_async(
            &device,
            &destination_device,
            0,
            &mut destination_host,
            0,
            byte_count.get(),
        )
        .unwrap();
    compute_stream
        .record_event(&device, &downloaded_event)
        .unwrap();
    downloaded_event.synchronize(&device).unwrap();
    transfer_stream.synchronize(&device).unwrap();

    assert_eq!(destination_host.as_slice(), source_host.as_slice());

    downloaded_event.destroy(&device).unwrap();
    uploaded_event.destroy(&device).unwrap();
    compute_stream.destroy(&device).unwrap();
    transfer_stream.destroy(&device).unwrap();
    destination_host.free(&device).unwrap();
    source_host.free(&device).unwrap();
    device.free_memory(destination_device).unwrap();
    device.free_memory(source_device).unwrap();
    device.close().unwrap();

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
