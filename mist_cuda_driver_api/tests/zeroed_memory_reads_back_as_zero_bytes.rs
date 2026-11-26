use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn zeroed_memory_reads_back_as_zero_bytes() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device.allocate_memory(4).unwrap();
    let mut read_bytes = [9_u8; 4];

    device
        .copy_to_device(&allocation, 0, &[1, 2, 3, 4])
        .unwrap();
    device
        .zero_memory(&allocation.sub_region(1, 2).unwrap())
        .unwrap();
    device
        .copy_from_device(&allocation, 0, &mut read_bytes)
        .unwrap();

    assert_eq!(read_bytes, [1, 0, 0, 4]);
}
