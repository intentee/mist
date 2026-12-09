use std::fmt::Debug;
use std::num::NonZeroU32;

use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use crate::nvfp4_row_blocks::Nvfp4RowBlocks;
use crate::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4QuantizedRowsLayout {
    pub row_count: NonZeroU32,
    pub row_bytes: Nvfp4RowBytes,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl Nvfp4QuantizedRowsLayout {
    /// # Errors
    ///
    /// Returns the [`QuantizedActivationRowFormatsError`] of rows whose NVFP4 block count overflows, of packed codes not on 16-byte boundaries, or of code or block-scale buffers too small for the rows.
    pub fn validate<TArgument: Debug>(
        self,
        [packed_code_rows_argument, block_scale_rows_argument]: [TArgument; 2],
    ) -> Result<(), QuantizedActivationRowFormatsError<TArgument>> {
        let Self {
            row_count,
            row_bytes,
            quantized_rows,
        } = self;

        let packed_codes_start = BufferStartSixteenByteAlignmentCheck {
            buffer: quantized_rows.packed_code_rows,
        };

        Nvfp4RowBlocks::of_rows(row_count, row_bytes).and_then(|blocks| {
            if packed_codes_start.starts_on_sixteen_byte_boundary() {
                blocks.ensure_held_by(
                    quantized_rows,
                    [packed_code_rows_argument, block_scale_rows_argument],
                )
            } else {
                Err(
                    QuantizedActivationRowFormatsError::Nvfp4ArgumentNotOnSixteenByteBoundaries {
                        argument: packed_code_rows_argument,
                    },
                )
            }
        })
    }
}
