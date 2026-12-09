use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

#[test]
fn required_byte_count_that_overflowed_is_rejected() {
    assert!(matches!(
        BufferArgumentRequiredBytes {
            argument: "rows",
            allocation: CudaDeviceRegion {
                device_pointer: 4_096,
                byte_count: usize::MAX,
            },
            required_byte_count: None,
        }
        .ensure_satisfied(),
        Err(KernelBufferArgumentCheckError::RequiredByteCountOverflow { argument: "rows" })
    ));
}
