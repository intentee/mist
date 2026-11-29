use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4RowQuantization {
    pub input_rows: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub quantized_rows: Nvfp4QuantizedRows,
}

impl Nvfp4RowQuantization {
    pub fn nvfp4_block_count(self) -> Result<c_uint, CudaKernelsError> {
        let [row_count, column_count] = [self.row_count.get(), self.column_count.get()];

        Nvfp4RowBytes::of_input_columns(self.column_count)
            .ok_or(CudaKernelsError::Nvfp4QuantizationColumnsNotWholeBlocks {
                column_count,
                block_element_count: Nvfp4RowBytes::block_element_count().get(),
            })
            .and_then(
                |Nvfp4RowBytes {
                     block_scale_byte_count,
                     ..
                 }| {
                    row_count.checked_mul(block_scale_byte_count.get()).ok_or(
                        CudaKernelsError::Nvfp4QuantizationBlockCountExceedsU32 {
                            row_count,
                            column_count,
                        },
                    )
                },
            )
    }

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
            column_count,
            quantized_rows:
                Nvfp4QuantizedRows {
                    packed_code_rows,
                    block_scale_rows,
                },
        } = self;

        self.nvfp4_block_count()
            .and_then(|block_count| {
                (PROJECTION_TILE.admits_vector_loads(input_rows, column_count, size_of::<u16>())
                    && packed_code_rows
                        .device_pointer
                        .is_multiple_of(u64::from(PROJECTION_TILE.vector_load_bytes)))
                .then_some(block_count)
                .ok_or(CudaKernelsError::Nvfp4QuantizationRowsNotVectorAligned)
            })
            .and_then(|block_count| {
                [
                    BufferRequirement {
                        argument: input_rows_argument,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: packed_code_rows_argument,
                        allocation: packed_code_rows,
                        required_byte_count: checked_region_byte_count(
                            &[
                                row_count.get(),
                                column_count.get() / Nvfp4RowBytes::elements_per_packed_byte(),
                            ],
                            size_of::<u8>(),
                        ),
                    },
                    BufferRequirement {
                        argument: block_scale_rows_argument,
                        allocation: block_scale_rows,
                        required_byte_count: checked_region_byte_count(
                            &[block_count],
                            size_of::<u8>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
