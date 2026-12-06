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
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4LinearRows<TCount = NonZeroU32> {
    pub input_rows: Nvfp4QuantizedRows,
    pub weight: Nvfp4Weight,
    pub accumulator_scales: CudaDeviceRegion,
    pub output_columns_per_accumulator_scale: NonZeroU32,
    pub row_count: TCount,
    pub input_row_bytes: Nvfp4RowBytes,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Nvfp4LinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> Nvfp4LinearRows {
        let Self {
            input_rows,
            weight,
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count,
            input_row_bytes,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4LinearRows {
            input_rows,
            weight,
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count: row_count.resolve(counts),
            input_row_bytes,
            output_column_count,
            output_rows,
        }
    }
}

impl Nvfp4LinearRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::warp_per_chain_segment_projection(self.output_column_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        if self.row_count.get() <= PROJECTION_TILE.mma_short_tile_rows {
            fixed_shape.planned_launch(CudaKernel::Nvfp4LinearMmaShortTiles, 1)
        } else if self.row_count.get() <= PROJECTION_TILE.mma_tall_tiles_max_call_rows {
            fixed_shape.planned_launch(
                CudaKernel::Nvfp4LinearMmaTallTiles,
                self.row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_tall_tile_rows),
            )
        } else {
            PlannedKernelLaunch::of_row_grid_tiles(
                CudaKernel::Nvfp4LinearMmaRowGridTiles,
                PROJECTION_TILE.mma_large_row_grid_tile,
                self.row_count,
                self.output_column_count,
            )
        }
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let kernel = self.planned_launch(fixed_shape).kernel;

        PROJECTION_TILE
            .ensure_nvfp4_mma_input_columns_whole_k_groups(kernel, self.input_row_bytes)
            .and_then(|()| fixed_shape.ensure_projection_grid(kernel))
            .and_then(|()| {
                PROJECTION_TILE.ensure_mma_operands_vector_aligned(
                    kernel,
                    &[
                        self.input_rows.packed_code_rows,
                        self.input_rows.block_scale_rows,
                        self.weight.packed_rows,
                        self.weight.block_scale_rows,
                    ],
                )
            })
            .and_then(|()| {
                self.buffer_requirements()
                    .into_iter()
                    .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }

    fn buffer_requirements(&self) -> [BufferRequirement; 6] {
        let &Self {
            input_rows:
                Nvfp4QuantizedRows {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count,
            input_row_bytes:
                Nvfp4RowBytes {
                    packed_byte_count,
                    block_scale_byte_count,
                    ..
                },
            output_column_count,
            output_rows,
        } = self;

        [
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4LinearRowsPackedInputRows,
                allocation: packed_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4LinearRowsInputBlockScaleRows,
                allocation: input_block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), block_scale_byte_count.get()],
                    size_of::<u8>(),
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
                argument: KernelBufferArgument::Nvfp4LinearRowsAccumulatorScales,
                allocation: accumulator_scales,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count
                        .get()
                        .div_ceil(output_columns_per_accumulator_scale.get())],
                    size_of::<f32>(),
                ),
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
    }
}

impl<TCount> WithoutBuffers for Nvfp4LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            accumulator_scales: self.accumulator_scales.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
