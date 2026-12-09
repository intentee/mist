use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;

#[test]
fn buffer_starting_off_a_sixteen_byte_boundary_is_not_aligned() {
    assert!(
        !BufferStartSixteenByteAlignmentCheck {
            buffer: CudaDeviceRegion {
                device_pointer: 4_104,
                byte_count: 64,
            },
        }
        .starts_on_sixteen_byte_boundary()
    );
}
