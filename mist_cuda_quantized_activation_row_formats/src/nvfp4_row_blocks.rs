use std::ffi::c_uint;
use std::fmt::Debug;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use crate::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4RowBlocks {
    pub block_count: c_uint,
}

impl Nvfp4RowBlocks {
    /// # Errors
    ///
    /// Returns the [`QuantizedActivationRowFormatsError`] of rows holding more 16-element blocks than fit u32.
    pub fn of_rows<TArgument: Debug>(
        row_count: NonZeroU32,
        row_bytes: Nvfp4RowBytes,
    ) -> Result<Self, QuantizedActivationRowFormatsError<TArgument>> {
        let [row_count, column_count] = [row_count.get(), row_bytes.columns().get()];

        row_count
            .checked_mul(row_bytes.block_scale_byte_count().get())
            .ok_or(
                QuantizedActivationRowFormatsError::Nvfp4BlockCountExceedsU32 {
                    row_count,
                    column_count,
                },
            )
            .map(|block_count| Self { block_count })
    }

    /// # Errors
    ///
    /// Returns the [`QuantizedActivationRowFormatsError`] of a packed code or block scale buffer too small for the blocks, or whose required byte count overflows.
    pub fn ensure_held_by<TArgument: Debug>(
        self,
        Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows,
            block_scale_rows,
        }: Nvfp4ActivationRowsAndBlockScales,
        [packed_code_rows_argument, block_scale_rows_argument]: [TArgument; 2],
    ) -> Result<(), QuantizedActivationRowFormatsError<TArgument>> {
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
        .map_err(QuantizedActivationRowFormatsError::BufferArgumentRejected)
    }
}
