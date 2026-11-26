use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn bytes_written_through_a_sub_region_land_at_its_offset() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device.allocate_memory(8).unwrap();
    let sub_region = allocation.sub_region(5, 2).unwrap();
    let mut read_bytes = [9_u8; 8];

    device.copy_to_device(&allocation, 0, &[0; 8]).unwrap();
    device.copy_to_device(&sub_region, 0, &[1, 2]).unwrap();
    device
        .copy_from_device(&allocation, 0, &mut read_bytes)
        .unwrap();

    assert_eq!(read_bytes, [0, 0, 0, 0, 0, 1, 2, 0]);
}
