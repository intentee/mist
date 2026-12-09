use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_quantized_rows_layout::Nvfp4QuantizedRowsLayout;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4RowQuantization {
    pub input_rows: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub row_bytes: Nvfp4RowBytes,
    pub quantized_rows: Nvfp4QuantizedRows,
}

impl Nvfp4RowQuantization {
    pub fn validate(
        self,
        [
            input_rows_argument,
            packed_code_rows_argument,
            block_scale_rows_argument,
        ]: [KernelBufferArgument; 3],
    ) -> Result<(), CudaKernelsError> {
        let Self {
            input_rows,
            row_count,
            row_bytes,
            quantized_rows,
        } = self;
        let alignment_bytes = u32::from(VECTOR_ACCESS_BYTES);
        let column_count = row_bytes.columns();

        RowBufferSixteenByteAccessCheck {
            rows: input_rows,
            row_element_count: column_count,
            element_byte_count: size_of::<u16>(),
        }
        .admits_sixteen_byte_access()
        .then_some(())
        .ok_or(
            CudaKernelsError::Nvfp4QuantizationArgumentNotVectorAligned {
                argument: input_rows_argument,
                alignment_bytes,
            },
        )
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: input_rows_argument,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            }
            .ensure_satisfied()
            .map_err(CudaKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            Nvfp4QuantizedRowsLayout {
                row_count,
                row_bytes,
                quantized_rows,
            }
            .validate([packed_code_rows_argument, block_scale_rows_argument])
        })
    }
}
