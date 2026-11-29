use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4ExpertLinearRows<TCount = NonZeroU32> {
    pub input_rows: Nvfp4ExpertInputRows<TCount>,
    pub weights: Nvfp4ExpertWeights,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Nvfp4ExpertLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> Nvfp4ExpertLinearRows {
        let Self {
            input_rows,
            weights,
            routing,
            expert_tiles,
            assignment_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4ExpertLinearRows {
            input_rows: input_rows.resolve(counts),
            weights,
            routing,
            expert_tiles,
            assignment_count: assignment_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl Nvfp4ExpertLinearRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::warp_per_output_column_tile_projection(self.output_column_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        fixed_shape.planned_launch(
            self.kernel(),
            self.routing.max_tile_count(self.assignment_count),
        )
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let kernel = self.kernel();

        self.routing
            .validate()
            .and_then(|()| PROJECTION_TILE.nvfp4_mma_row_bytes(kernel, self.input_column_count))
            .and_then(|row_bytes| {
                fixed_shape
                    .ensure_projection_grid(kernel)
                    .and_then(|()| self.ensure_whole_tile_accumulator_scales())
                    .and_then(|()| {
                        PROJECTION_TILE
                            .ensure_mma_operands_vector_aligned(kernel, &self.mma_operands())
                    })
                    .and_then(|()| {
                        self.buffer_requirements(row_bytes)
                            .into_iter()
                            .chain(self.expert_tiles.requirements(
                                self.routing.max_tile_count(self.assignment_count),
                                [
                                    KernelBufferArgument::Nvfp4ExpertLinearRowsTileExperts,
                                    KernelBufferArgument::Nvfp4ExpertLinearRowsTileFirstRows,
                                    KernelBufferArgument::Nvfp4ExpertLinearRowsTileRowCounts,
                                    KernelBufferArgument::Nvfp4ExpertLinearRowsTileCount,
                                ],
                            ))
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
    ) -> Vec<BufferRequirement> {
        let &Self {
            input_rows,
            weights:
                Nvfp4ExpertWeights {
                    packed_rows,
                    block_scale_rows,
                    accumulator_scales,
                    output_columns_per_accumulator_scale,
                },
            routing,
            assignment_count,
            output_column_count,
            output_rows,
            ..
        } = self;
        let expert_weight_rows = routing
            .expert_count
            .get()
            .saturating_mul(output_column_count.get());
        let Nvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows: input_block_scale_rows,
        } = self.input_token_rows();
        let input_row_count = match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => assignment_count,
            Nvfp4ExpertInputRows::TokenRows { token_count, .. } => token_count,
        };
        let token_indices = match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => Vec::new(),
            Nvfp4ExpertInputRows::TokenRows {
                grouped_row_token_indices,
                ..
            } => vec![BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsGroupedRowTokenIndices,
                allocation: grouped_row_token_indices,
                required_byte_count: checked_region_byte_count(
                    &[assignment_count.get()],
                    size_of::<u32>(),
                ),
            }],
        };

        [
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsPackedInputRows,
                allocation: packed_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[input_row_count.get(), packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsInputBlockScaleRows,
                allocation: input_block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[input_row_count.get(), block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsPackedWeightRows,
                allocation: packed_rows,
                required_byte_count: checked_region_byte_count(
                    &[expert_weight_rows, packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsBlockScaleRows,
                allocation: block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[expert_weight_rows, block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsAccumulatorScales,
                allocation: accumulator_scales,
                required_byte_count: checked_region_byte_count(
                    &[
                        routing.expert_count.get(),
                        output_column_count.get() / output_columns_per_accumulator_scale,
                    ],
                    size_of::<f32>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::Nvfp4ExpertLinearRowsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[assignment_count.get(), output_column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .chain(token_indices)
        .collect()
    }

    fn ensure_whole_tile_accumulator_scales(&self) -> Result<(), CudaKernelsError> {
        let [
            output_columns_per_accumulator_scale,
            output_column_count,
            tile_column_count,
        ] = [
            self.weights.output_columns_per_accumulator_scale.get(),
            self.output_column_count.get(),
            PROJECTION_TILE.mma_output_columns_per_warp,
        ];

        (output_column_count.is_multiple_of(output_columns_per_accumulator_scale)
            && output_columns_per_accumulator_scale.is_multiple_of(tile_column_count))
        .then_some(())
        .ok_or(
            CudaKernelsError::Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
                output_columns_per_accumulator_scale,
                output_column_count,
                tile_column_count,
            },
        )
    }

    const fn input_token_rows(&self) -> Nvfp4QuantizedRows {
        match self.input_rows {
            Nvfp4ExpertInputRows::GroupedRows(grouped_rows) => grouped_rows,
            Nvfp4ExpertInputRows::TokenRows { token_rows, .. } => token_rows,
        }
    }

    const fn kernel(&self) -> CudaKernel {
        match self.input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => CudaKernel::Nvfp4ExpertLinearMmaTiles,
            Nvfp4ExpertInputRows::TokenRows { .. } => {
                CudaKernel::Nvfp4ExpertLinearMmaTilesGatheringTokenRows
            }
        }
    }

    const fn mma_operands(&self) -> [CudaDeviceRegion; 4] {
        let Nvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows,
        } = self.input_token_rows();

        [
            packed_code_rows,
            block_scale_rows,
            self.weights.packed_rows,
            self.weights.block_scale_rows,
        ]
    }
}
