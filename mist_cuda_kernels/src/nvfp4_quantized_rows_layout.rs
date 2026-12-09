use std::num::NonZeroU32;

use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_row_blocks::Nvfp4RowBlocks;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4QuantizedRowsLayout {
    pub row_count: NonZeroU32,
    pub row_bytes: Nvfp4RowBytes,
    pub quantized_rows: Nvfp4QuantizedRows,
}

impl Nvfp4QuantizedRowsLayout {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of rows whose NVFP4 block count overflows, of packed codes not aligned to 16 bytes, or of code or block-scale buffers too small for the rows.
    pub fn validate(
        self,
        [packed_code_rows_argument, block_scale_rows_argument]: [KernelBufferArgument; 2],
    ) -> Result<(), CudaKernelsError> {
        let Self {
            row_count,
            row_bytes,
            quantized_rows,
        } = self;
        let alignment_bytes = u32::from(VECTOR_ACCESS_BYTES);

        Nvfp4RowBlocks::of_rows(row_count, row_bytes).and_then(|blocks| {
            BufferStartSixteenByteAlignmentCheck {
                buffer: quantized_rows.packed_code_rows,
            }
            .starts_on_sixteen_byte_boundary()
            .then_some(blocks)
            .ok_or(
                CudaKernelsError::Nvfp4QuantizationArgumentNotVectorAligned {
                    argument: packed_code_rows_argument,
                    alignment_bytes,
                },
            )
            .and_then(|blocks| {
                blocks.ensure_held_by(
                    quantized_rows,
                    [packed_code_rows_argument, block_scale_rows_argument],
                )
            })
        })
    }
}
