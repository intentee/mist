use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4RowBlocks {
    pub block_count: c_uint,
}

impl Nvfp4RowBlocks {
    pub(crate) fn of_rows(
        row_count: NonZeroU32,
        row_bytes: Nvfp4RowBytes,
    ) -> Result<Self, CudaKernelsError> {
        let column_count = row_bytes.columns();
        let block_scale_byte_count = row_bytes.block_scale_byte_count();

        let [row_count, column_count] = [row_count.get(), column_count.get()];

        row_count
            .checked_mul(block_scale_byte_count.get())
            .ok_or(CudaKernelsError::Nvfp4QuantizationBlockCountExceedsU32 {
                row_count,
                column_count,
            })
            .map(|block_count| Self { block_count })
    }

    pub(crate) fn ensure_held_by(
        self,
        Nvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows,
        }: Nvfp4QuantizedRows,
        [packed_code_rows_argument, block_scale_rows_argument]: [KernelBufferArgument; 2],
    ) -> Result<(), CudaKernelsError> {
        let Self { block_count } = self;

        [
            BufferArgumentRequiredBytes {
                argument: packed_code_rows_argument,
                allocation: packed_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[
                        block_count,
                        Nvfp4RowBytes::block_element_count().get()
                            / Nvfp4RowBytes::elements_per_packed_byte(),
                    ],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: block_scale_rows_argument,
                allocation: block_scale_rows,
                required_byte_count: checked_region_byte_count(&[block_count], size_of::<u8>()),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(CudaKernelsError::BufferArgumentRejected)
    }
}
