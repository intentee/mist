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
use crate::nvfp4_weight::Nvfp4Weight;
use crate::row_tiling::RowTiling;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4LinearRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weight: Nvfp4Weight,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Nvfp4LinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> Nvfp4LinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4LinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl Nvfp4LinearRows {
    pub(crate) fn row_tiling(&self) -> RowTiling {
        let &Self {
            input_rows,
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                    ..
                },
            input_column_count,
            output_column_count,
            ..
        } = self;
        let chunk_block_scale_bytes = PROJECTION_TILE
            .chunk_input_columns
            .checked_div(Nvfp4RowBytes::block_element_count().get());

        match Nvfp4RowBytes::of_input_columns(input_column_count).zip(chunk_block_scale_bytes) {
            Some((
                Nvfp4RowBytes {
                    packed_byte_count, ..
                },
                chunk_block_scale_bytes,
            )) if input_column_count
                .get()
                .is_multiple_of(PROJECTION_TILE.chunk_input_columns)
                && block_scale_rows
                    .device_pointer
                    .is_multiple_of(u64::from(chunk_block_scale_bytes))
                && PROJECTION_TILE.admits_vector_loads(
                    input_rows,
                    input_column_count,
                    size_of::<u16>(),
                )
                && PROJECTION_TILE.admits_vector_loads(
                    packed_rows,
                    packed_byte_count,
                    size_of::<u8>(),
                ) =>
            {
                RowTiling::Available {
                    column_block_count: output_column_count
                        .get()
                        .div_ceil(PROJECTION_TILE.columns()),
                }
            }
            Some(_) | None => RowTiling::Unavailable,
        }
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                    global_scale,
                },
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;
        let input_columns_not_whole_blocks =
            CudaKernelsError::Nvfp4LinearRowsInputColumnsNotWholeBlocks {
                input_column_count: input_column_count.get(),
                block_element_count: Nvfp4RowBytes::block_element_count().get(),
            };

        Nvfp4RowBytes::of_input_columns(input_column_count)
            .ok_or(input_columns_not_whole_blocks)
            .and_then(
                |Nvfp4RowBytes {
                     packed_byte_count,
                     block_scale_byte_count,
                 }| {
                    fixed_shape
                        .ensure_projection_grid(CudaKernel::Nvfp4LinearRows)
                        .and_then(|()| {
                            [
                                BufferRequirement {
                                    argument: KernelBufferArgument::Nvfp4LinearRowsInputRows,
                                    allocation: input_rows,
                                    required_byte_count: checked_region_byte_count(
                                        &[row_count.get(), input_column_count.get()],
                                        size_of::<u16>(),
                                    ),
                                },
                                BufferRequirement {
                                    argument: KernelBufferArgument::Nvfp4LinearRowsPackedWeightRows,
                                    allocation: packed_rows,
                                    required_byte_count: checked_region_byte_count(
                                        &[output_column_count.get(), packed_byte_count.get()],
                                        size_of::<u8>(),
                                    ),
                                },
                                BufferRequirement {
                                    argument: KernelBufferArgument::Nvfp4LinearRowsBlockScaleRows,
                                    allocation: block_scale_rows,
                                    required_byte_count: checked_region_byte_count(
                                        &[output_column_count.get(), block_scale_byte_count.get()],
                                        size_of::<u8>(),
                                    ),
                                },
                                BufferRequirement {
                                    argument: KernelBufferArgument::Nvfp4LinearRowsGlobalScale,
                                    allocation: global_scale,
                                    required_byte_count: Some(size_of::<f32>()),
                                },
                                BufferRequirement {
                                    argument: KernelBufferArgument::Nvfp4LinearRowsOutputRows,
                                    allocation: output_rows,
                                    required_byte_count: checked_region_byte_count(
                                        &[row_count.get(), output_column_count.get()],
                                        size_of::<u16>(),
                                    ),
                                },
                            ]
                            .into_iter()
                            .try_for_each(BufferRequirement::ensure_satisfied)
                        })
                },
            )
    }
}
