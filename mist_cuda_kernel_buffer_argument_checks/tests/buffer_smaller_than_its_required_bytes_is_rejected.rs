use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

#[test]
fn buffer_smaller_than_its_required_bytes_is_rejected() {
    assert!(matches!(
        BufferArgumentRequiredBytes {
            argument: "rows",
            allocation: CudaDeviceRegion {
                device_pointer: 4_096,
                byte_count: 63,
            },
            required_byte_count: Some(64),
        }
        .ensure_satisfied(),
        Err(KernelBufferArgumentCheckError::BufferTooSmall {
            argument: "rows",
            required_byte_count: 64,
            allocation_byte_count: 63,
        })
    ));
}
