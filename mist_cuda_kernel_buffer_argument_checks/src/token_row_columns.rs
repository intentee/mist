use std::fmt::Debug;
use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use crate::constants::VECTOR_ACCESS_BYTES;
use crate::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use crate::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenRowColumns {
    pub rows: CudaDeviceRegion,
    pub row_column_count: NonZeroU32,
    pub first_column: u32,
}

impl TokenRowColumns {
    #[must_use]
    pub fn admits_sixteen_byte_access(self, element_byte_count: usize) -> bool {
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

    /// # Errors
    ///
    /// Returns the [`KernelBufferArgumentCheckError`] of columns past the end of a row, or of rows too small for the tokens or whose required byte count overflows.
    pub fn ensure_holds<TArgument: Copy + Debug>(
        self,
        argument: TArgument,
        token_count: NonZeroU32,
        column_count: u64,
        element_byte_count: usize,
    ) -> Result<(), KernelBufferArgumentCheckError<TArgument>> {
        let Self {
            rows,
            row_column_count,
            first_column,
        } = self;

        (u64::from(first_column).saturating_add(column_count) <= u64::from(row_column_count.get()))
            .then_some(())
            .ok_or(KernelBufferArgumentCheckError::ColumnsPastRowEnd {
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
