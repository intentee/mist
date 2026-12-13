use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;
use mist_cuda_projection_tile_shapes::mma_operand_start_alignment::MmaOperandStartAlignment;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::NVFP4_EXPERT_SMALL_M_THREADS;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4ExpertGateUpSwigluQuantizeRows {
    pub token_rows: Nvfp4ActivationRowsAndBlockScales,
    pub token_count: NonZeroU32,
    pub grouped_row_token_indices: CudaDeviceRegion,
    pub weights: Nvfp4ExpertWeights,
    pub expert_down_input_global_scales: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: NonZeroU32,
    pub input_row_bytes: Nvfp4RowBytes,
    pub intermediate_row_bytes: Nvfp4RowBytes,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl Nvfp4ExpertGateUpSwigluQuantizeRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape {
            block_count_y: self
                .intermediate_row_bytes
                .columns()
                .get()
                .div_ceil(PROJECTION_TILE.mma_output_columns_per_warp),
            threads_per_block: NVFP4_EXPERT_SMALL_M_THREADS,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        fixed_shape.planned_launch(
            RoutedExpertsKernel::Nvfp4ExpertGateUpSwigluQuantizeSmallM,
            self.routing.max_tile_count(self.assignment_count),
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let kernel = RoutedExpertsKernel::Nvfp4ExpertGateUpSwigluQuantizeSmallM;
        let intermediate_columns = self.intermediate_row_bytes.columns().get();
        let two_inter = intermediate_columns.saturating_mul(2);
        let output_cols_per_scale = self.weights.output_columns_per_accumulator_scale.get();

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
            .and_then(|()| {
                (output_cols_per_scale == intermediate_columns
                    && intermediate_columns
                        .is_multiple_of(PROJECTION_TILE.mma_output_columns_per_warp))
                .then_some(())
                .ok_or(
                    RoutedExpertsKernelsError::Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
                        output_columns_per_accumulator_scale: output_cols_per_scale,
                        output_column_count: two_inter,
                        tile_column_count: PROJECTION_TILE.mma_output_columns_per_warp,
                    },
                )
            })
            .and_then(|()| {
                MmaOperandStartAlignment {
                    kernel,
                    operands: [
                        self.token_rows.packed_code_rows,
                        self.token_rows.block_scale_rows,
                        self.weights.packed_rows,
                        self.weights.block_scale_rows,
                    ],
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

    fn buffer_requirements(&self) -> [BufferArgumentRequiredBytes<RoutedExpertsBufferArgument>; 9] {
        let two_inter = self
            .intermediate_row_bytes
            .columns()
            .get()
            .saturating_mul(2);
        let weight_rows = self.routing.expert_count.get().saturating_mul(two_inter);
        let in_packed = self.input_row_bytes.packed_byte_count().get();
        let in_scales = self.input_row_bytes.block_scale_byte_count().get();
        let out_packed = self.intermediate_row_bytes.packed_byte_count().get();
        let out_scales = self.intermediate_row_bytes.block_scale_byte_count().get();
        let tokens = self.token_count.get();
        let assignments = self.assignment_count.get();
        let experts = self.routing.expert_count.get();

        [
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsPackedInputRows,
                allocation: self.token_rows.packed_code_rows,
                required_byte_count: checked_region_byte_count(&[tokens, in_packed], size_of::<u8>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsInputBlockScaleRows,
                allocation: self.token_rows.block_scale_rows,
                required_byte_count: checked_region_byte_count(&[tokens, in_scales], size_of::<u8>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsGroupedRowTokenIndices,
                allocation: self.grouped_row_token_indices,
                required_byte_count: checked_region_byte_count(&[assignments], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsPackedWeightRows,
                allocation: self.weights.packed_rows,
                required_byte_count: checked_region_byte_count(&[weight_rows, in_packed], size_of::<u8>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsBlockScaleRows,
                allocation: self.weights.block_scale_rows,
                required_byte_count: checked_region_byte_count(&[weight_rows, in_scales], size_of::<u8>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::Nvfp4ExpertLinearRowsAccumulatorScales,
                allocation: self.weights.accumulator_scales,
                required_byte_count: checked_region_byte_count(&[experts, 2], size_of::<f32>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsExpertDownInputGlobalScales,
                allocation: self.expert_down_input_global_scales,
                required_byte_count: checked_region_byte_count(&[experts], size_of::<Nvfp4InputGlobalScale>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsPackedCodeRows,
                allocation: self.quantized_rows.packed_code_rows,
                required_byte_count: checked_region_byte_count(&[assignments, out_packed], size_of::<u8>()),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsBlockScaleRows,
                allocation: self.quantized_rows.block_scale_rows,
                required_byte_count: checked_region_byte_count(&[assignments, out_scales], size_of::<u8>()),
            },
        ]
    }
}
