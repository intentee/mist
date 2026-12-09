use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;
use mist_cuda_projection_tile_shapes::mma_operand_start_alignment::MmaOperandStartAlignment;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::NVFP4_EXPERT_TILE;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

const fn nvfp4_expert_tile_fixed_launch_shape(output_column_count: NonZeroU32) -> FixedLaunchShape {
    FixedLaunchShape {
        block_count_y: output_column_count.get().div_ceil(
            PROJECTION_TILE
                .mma_output_columns_per_warp
                .saturating_mul(NVFP4_EXPERT_TILE.mma_warps),
        ),
        threads_per_block: NVFP4_EXPERT_TILE
            .warps_with_staging
            .saturating_mul(THREADS_PER_WARP),
        row_tiling: RowTiling::Unavailable,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4ExpertLinearRows<TCount = NonZeroU32> {
    pub input_rows: Nvfp4ExpertInputRows<TCount>,
    pub weights: Nvfp4ExpertWeights,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: TCount,
    pub input_row_bytes: Nvfp4RowBytes,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Nvfp4ExpertLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> Nvfp4ExpertLinearRows {
        let Self {
            input_rows,
            weights,
            routing,
            expert_tiles,
            assignment_count,
            input_row_bytes,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4ExpertLinearRows {
            input_rows: input_rows.resolve(counts),
            weights,
            routing,
            expert_tiles,
            assignment_count: assignment_count.resolve(counts),
            input_row_bytes,
            output_column_count,
            output_rows,
        }
    }
}

impl Nvfp4ExpertLinearRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        nvfp4_expert_tile_fixed_launch_shape(self.output_column_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        fixed_shape.planned_launch(
            self.kernel(),
            self.routing.max_tile_count(self.assignment_count),
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let kernel = self.kernel();

        self.routing
            .validate()
            .and_then(|()| {
                PROJECTION_TILE
                    .ensure_nvfp4_mma_input_columns_whole_k_groups(kernel, self.input_row_bytes)
                    .map_err(RoutedExpertsKernelsError::ExpertProjectionOutsideTileShapes)
            })
            .and_then(|()| {
                ProjectionGrid {
                    kernel,
                    fixed_shape,
                }
                .ensure_within_grid_limit()
                .map_err(RoutedExpertsKernelsError::ExpertProjectionOutsideTileShapes)
            })
            .and_then(|()| self.ensure_whole_tile_accumulator_scales())
            .and_then(|()| {
                MmaOperandStartAlignment {
                    kernel,
                    operands: self.mma_operands(),
                }
                .ensure_starts_on_sixteen_byte_boundaries()
                .map_err(RoutedExpertsKernelsError::ExpertProjectionOutsideTileShapes)
            })
            .and_then(|()| {
                self.buffer_requirements()
                    .into_iter()
                    .chain(self.expert_tiles.requirements(
                        self.routing.max_tile_count(self.assignment_count),
                        [
                            RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsTileExperts,
                            RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsTileFirstRows,
                            RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsTileRowCounts,
                            RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsTileCount,
                        ],
                    ))
                    .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                    .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
            })
    }

    fn buffer_requirements(&self) -> Vec<BufferArgumentRequiredBytes<RoutedExpertsBufferArgument>> {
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
            input_row_bytes,
            output_column_count,
            output_rows,
            ..
        } = self;
        let packed_byte_count = input_row_bytes.packed_byte_count();
        let block_scale_byte_count = input_row_bytes.block_scale_byte_count();
        let expert_weight_rows = routing
            .expert_count
            .get()
            .saturating_mul(output_column_count.get());
        let Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows,
            block_scale_rows: input_block_scale_rows,
        } = self.input_token_rows();
        let input_row_count = match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => assignment_count,
            Nvfp4ExpertInputRows::TokenRows { token_count, .. } => token_count,
        };

        [
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsPackedInputRows,
                allocation: packed_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[input_row_count.get(), packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsInputBlockScaleRows,
                allocation: input_block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[input_row_count.get(), block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsPackedWeightRows,
                allocation: packed_rows,
                required_byte_count: checked_region_byte_count(
                    &[expert_weight_rows, packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsBlockScaleRows,
                allocation: block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[expert_weight_rows, block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsAccumulatorScales,
                allocation: accumulator_scales,
                required_byte_count: checked_region_byte_count(
                    &[
                        routing.expert_count.get(),
                        output_column_count.get() / output_columns_per_accumulator_scale,
                    ],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[assignment_count.get(), output_column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .chain(self.grouped_row_token_indices_requirement())
        .collect()
    }

    fn ensure_whole_tile_accumulator_scales(&self) -> Result<(), RoutedExpertsKernelsError> {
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
            RoutedExpertsKernelsError::Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
                output_columns_per_accumulator_scale,
                output_column_count,
                tile_column_count,
            },
        )
    }

    fn grouped_row_token_indices_requirement(
        &self,
    ) -> Option<BufferArgumentRequiredBytes<RoutedExpertsBufferArgument>> {
        match self.input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => None,
            Nvfp4ExpertInputRows::TokenRows {
                grouped_row_token_indices,
                ..
            } => Some(BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsGroupedRowTokenIndices,
                allocation: grouped_row_token_indices,
                required_byte_count: checked_region_byte_count(
                    &[self.assignment_count.get()],
                    size_of::<u32>(),
                ),
            }),
        }
    }

    const fn input_token_rows(&self) -> Nvfp4ActivationRowsAndBlockScales {
        match self.input_rows {
            Nvfp4ExpertInputRows::GroupedRows(grouped_rows) => grouped_rows,
            Nvfp4ExpertInputRows::TokenRows { token_rows, .. } => token_rows,
        }
    }

    const fn kernel(&self) -> RoutedExpertsKernel {
        match self.input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => RoutedExpertsKernel::Nvfp4ExpertLinearMmaTiles,
            Nvfp4ExpertInputRows::TokenRows { .. } => {
                RoutedExpertsKernel::Nvfp4ExpertLinearMmaTilesGatheringTokenRows
            }
        }
    }

    const fn mma_operands(&self) -> [CudaDeviceRegion; 4] {
        let Nvfp4ActivationRowsAndBlockScales {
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

impl<TCount> WithoutBuffers for Nvfp4ExpertLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weights: self.weights.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
