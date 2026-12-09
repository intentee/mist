use std::fmt::Debug;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use crate::nvfp4_quantized_rows_layout::Nvfp4QuantizedRowsLayout;
use crate::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4RowQuantization {
    pub input_rows: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub row_bytes: Nvfp4RowBytes,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl Nvfp4RowQuantization {
    /// # Errors
    ///
    /// Returns the [`QuantizedActivationRowFormatsError`] of BF16 input rows not on 16-byte boundaries or too small for the rows, or of the rows' NVFP4 layout.
    pub fn validate<TArgument: Debug>(
        self,
        [
            input_rows_argument,
            packed_code_rows_argument,
            block_scale_rows_argument,
        ]: [TArgument; 3],
    ) -> Result<(), QuantizedActivationRowFormatsError<TArgument>> {
        let Self {
            input_rows,
            row_count,
            row_bytes,
            quantized_rows,
        } = self;
        let column_count = row_bytes.columns();
        let input_rows_access = RowBufferSixteenByteAccessCheck {
            rows: input_rows,
            row_element_count: column_count,
            element_byte_count: size_of::<u16>(),
        };

        if input_rows_access.admits_sixteen_byte_access() {
            BufferArgumentRequiredBytes {
                argument: input_rows_argument,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            }
            .ensure_satisfied()
            .map_err(QuantizedActivationRowFormatsError::BufferArgumentRejected)
            .and_then(|()| {
                Nvfp4QuantizedRowsLayout {
                    row_count,
                    row_bytes,
                    quantized_rows,
                }
                .validate([packed_code_rows_argument, block_scale_rows_argument])
            })
        } else {
            Err(
                QuantizedActivationRowFormatsError::Nvfp4ArgumentNotOnSixteenByteBoundaries {
                    argument: input_rows_argument,
                },
            )
        }
    }
}
