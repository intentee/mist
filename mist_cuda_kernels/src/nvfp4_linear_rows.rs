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
use crate::nvfp4_weight::Nvfp4Weight;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4LinearRows<TCount = NonZeroU32> {
    pub input_rows: Nvfp4TokenRows,
    pub weight: Nvfp4Weight,
    pub accumulator_scale: CudaDeviceRegion,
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
            accumulator_scale,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4LinearRows {
            input_rows,
            weight,
            accumulator_scale,
            row_count: row_count.resolve(counts),
            input_column_count,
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
        } else {
            fixed_shape.planned_launch(
                CudaKernel::Nvfp4LinearMmaTallTiles,
                self.row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_tall_tile_rows),
            )
        }
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let input_column_count = self.input_column_count;
        let k_group_input_columns = PROJECTION_TILE
            .mma_k_group_row_bytes
            .saturating_mul(Nvfp4RowBytes::elements_per_packed_byte().get());
        let input_columns_not_whole_k_groups =
            CudaKernelsError::Nvfp4LinearRowsInputColumnsNotWholeKGroups {
                input_column_count: input_column_count.get(),
                k_group_input_columns,
            };

        input_column_count
            .get()
            .is_multiple_of(k_group_input_columns)
            .then(|| Nvfp4RowBytes::of_input_columns(input_column_count))
            .flatten()
            .ok_or(input_columns_not_whole_k_groups)
            .and_then(|row_bytes| {
                fixed_shape
                    .ensure_projection_grid(CudaKernel::Nvfp4LinearMmaShortTiles)
                    .and_then(|()| self.ensure_vector_aligned())
                    .and_then(|()| {
                        self.buffer_requirements(row_bytes)
                            .into_iter()
                            .try_for_each(BufferRequirement::ensure_satisfied)
                    })
            })
    }

    fn buffer_requirements(
        &self,
        Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
        }: Nvfp4RowBytes,
    ) -> [BufferRequirement; 6] {
        let &Self {
            input_rows:
                Nvfp4TokenRows {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            accumulator_scale,
            row_count,
            output_column_count,
            output_rows,
            ..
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
                argument: KernelBufferArgument::Nvfp4LinearRowsAccumulatorScale,
                allocation: accumulator_scale,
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
    }

    fn ensure_vector_aligned(&self) -> Result<(), CudaKernelsError> {
        [
            self.input_rows.packed_code_rows,
            self.input_rows.block_scale_rows,
            self.weight.packed_rows,
            self.weight.block_scale_rows,
        ]
        .iter()
        .all(|&CudaDeviceRegion { device_pointer, .. }| {
            device_pointer.is_multiple_of(u64::from(PROJECTION_TILE.vector_load_bytes))
        })
        .then_some(())
        .ok_or(CudaKernelsError::MmaOperandsNotVectorAligned {
            kernel: CudaKernel::Nvfp4LinearMmaShortTiles,
        })
    }
}
