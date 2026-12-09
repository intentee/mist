use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;

#[test]
fn rows_starting_off_a_sixteen_byte_boundary_do_not_admit_sixteen_byte_access() {
    assert!(
        !RowBufferSixteenByteAccessCheck {
            rows: CudaDeviceRegion {
                device_pointer: 4_104,
                byte_count: 64,
            },
            row_element_count: NonZeroU32::new(8).unwrap(),
            element_byte_count: size_of::<u16>(),
        }
        .admits_sixteen_byte_access()
    );
}
