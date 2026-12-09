use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenRowColumns {
    pub rows: CudaDeviceRegion,
    pub row_column_count: NonZeroU32,
    pub first_column: u32,
}

impl TokenRowColumns {
    pub(crate) fn admits_vector_loads(self, element_byte_count: usize) -> bool {
        let Self {
            rows,
            row_column_count,
            first_column,
        } = self;

        RowBufferSixteenByteAccessCheck {
            rows,
            row_element_count: row_column_count,
            element_byte_count,
        }
        .admits_sixteen_byte_access()
            && checked_region_byte_count(&[first_column], element_byte_count).is_some_and(
                |first_column_byte_offset| {
                    first_column_byte_offset.is_multiple_of(usize::from(VECTOR_ACCESS_BYTES))
                },
            )
    }

    pub(crate) fn ensure_holds(
        self,
        argument: KernelBufferArgument,
        token_count: NonZeroU32,
        column_count: u64,
        element_byte_count: usize,
    ) -> Result<(), CudaKernelsError> {
        let Self {
            rows,
            row_column_count,
            first_column,
        } = self;

        (u64::from(first_column).saturating_add(column_count) <= u64::from(row_column_count.get()))
            .then_some(())
            .ok_or(CudaKernelsError::TokenRowColumnsPastRowEnd {
                argument,
                first_column,
                column_count,
                row_column_count,
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument,
                    allocation: rows,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get(), row_column_count.get()],
                        element_byte_count,
                    ),
                }
                .ensure_satisfied()
                .map_err(CudaKernelsError::BufferArgumentRejected)
            })
    }
}

impl WithoutBuffers for TokenRowColumns {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            ..self
        }
    }
}
