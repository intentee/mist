use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn bytes_copied_within_the_device_land_in_the_destination() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device.allocate_memory(6).unwrap();
    let mut read_bytes = [9_u8; 6];

    device
        .copy_to_device(&allocation, 0, &[1, 2, 3, 0, 0, 0])
        .unwrap();
    device
        .copy_within_device(
            &allocation.sub_region(0, 3).unwrap(),
            &allocation.sub_region(3, 3).unwrap(),
        )
        .unwrap();
    device
        .copy_from_device(&allocation, 0, &mut read_bytes)
        .unwrap();

    assert_eq!(read_bytes, [1, 2, 3, 1, 2, 3]);
}
