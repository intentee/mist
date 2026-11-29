use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_token_rows::Nvfp4TokenRows;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct QuantizeNvfp4TokenRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub input_global_scale: CudaDeviceRegion,
    pub quantized_rows: Nvfp4TokenRows,
}

impl<TCount: CountExpression> QuantizeNvfp4TokenRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> QuantizeNvfp4TokenRows {
        let Self {
            input_rows,
            row_count,
            column_count,
            input_global_scale,
            quantized_rows,
        } = self;

        QuantizeNvfp4TokenRows {
            input_rows,
            row_count: row_count.resolve(counts),
            column_count,
            input_global_scale,
            quantized_rows,
        }
    }
}

impl QuantizeNvfp4TokenRows {
    pub(crate) fn planned_launch(&self, fixed_shape: FixedLaunchShape) -> PlannedKernelLaunch {
        fixed_shape.planned_launch(
            CudaKernel::QuantizeNvfp4TokenRows,
            self.row_count
                .get()
                .saturating_mul(self.column_count.get() / Nvfp4RowBytes::block_element_count())
                .div_ceil(fixed_shape.threads_per_block),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            row_count,
            column_count,
            input_global_scale,
            quantized_rows:
                Nvfp4TokenRows {
                    packed_code_rows,
                    block_scale_rows,
                },
        } = self;
        let block_element_count = Nvfp4RowBytes::block_element_count();
        let [
            row_count_value,
            column_count_value,
            block_element_count_value,
        ] = [
            row_count.get(),
            column_count.get(),
            block_element_count.get(),
        ];

        column_count_value
            .is_multiple_of(block_element_count_value)
            .then_some(column_count_value / block_element_count)
            .ok_or(CudaKernelsError::Nvfp4QuantizationColumnsNotWholeBlocks {
                column_count: column_count_value,
                block_element_count: block_element_count_value,
            })
            .and_then(|blocks_per_row| {
                row_count_value.checked_mul(blocks_per_row).ok_or(
                    CudaKernelsError::Nvfp4QuantizationBlockCountExceedsU32 {
                        row_count: row_count_value,
                        column_count: column_count_value,
                    },
                )
            })
            .and_then(|block_count: c_uint| {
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
                        argument: KernelBufferArgument::QuantizeNvfp4TokenRowsInputRows,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::QuantizeNvfp4TokenRowsInputGlobalScale,
                        allocation: input_global_scale,
                        required_byte_count: checked_region_byte_count(&[2], size_of::<f32>()),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::QuantizeNvfp4TokenRowsPackedCodeRows,
                        allocation: packed_code_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), column_count.get() / 2],
                            size_of::<u8>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::QuantizeNvfp4TokenRowsBlockScaleRows,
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
