use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

#[test]
fn buffer_holding_exactly_its_required_bytes_is_accepted() {
    BufferArgumentRequiredBytes {
        argument: "rows",
        allocation: CudaDeviceRegion {
            device_pointer: 4_096,
            byte_count: 64,
        },
        required_byte_count: Some(64),
    }
    .ensure_satisfied()
    .unwrap();
}
