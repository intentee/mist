use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_row_blocks::Nvfp4RowBlocks;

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
            row_bytes:
                row_bytes @ Nvfp4RowBytes {
                    input_width: column_count,
                    ..
                },
            quantized_rows,
        } = self;

        Nvfp4RowBlocks::of_rows(row_count, row_bytes)
            .and_then(|blocks| {
                (PROJECTION_TILE.admits_vector_loads(input_rows, column_count, size_of::<u16>())
                    && quantized_rows
                        .packed_code_rows
                        .device_pointer
                        .is_multiple_of(u64::from(PROJECTION_TILE.vector_load_bytes)))
                .then_some(blocks)
                .ok_or(CudaKernelsError::Nvfp4QuantizationRowsNotVectorAligned)
            })
            .and_then(|blocks| {
                BufferRequirement {
                    argument: input_rows_argument,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), column_count.get()],
                        size_of::<u16>(),
                    ),
                }
                .ensure_satisfied()
                .and_then(|()| {
                    blocks.ensure_held_by(
                        quantized_rows,
                        [packed_code_rows_argument, block_scale_rows_argument],
                    )
                })
            })
    }
}
