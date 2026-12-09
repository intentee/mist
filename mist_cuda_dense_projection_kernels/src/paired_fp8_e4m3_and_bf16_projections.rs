use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::constants::BF16_ELEMENT_BYTES;
use crate::constants::FP8_E4M3_LINEAR_ROWS_KIND;
use crate::constants::PAIRED_BF16_PROJECTION_KIND;
use crate::constants::PAIRED_FP8_E4M3_AND_BF16_KERNEL_SELECTOR;
use crate::constants::PAIRED_FP8_E4M3_SPLIT_OUTPUT_BUFFER_NAMES;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::linear_rows::LinearRows;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedFp8E4m3AndBf16Projections<TCount = NonZeroU32> {
    pub fp8_e4m3: Fp8E4m3SplitOutputLinearRows<TCount>,
    pub bf16: PairedBf16Projection,
}

impl<TCount: CountExpression> PairedFp8E4m3AndBf16Projections<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> PairedFp8E4m3AndBf16Projections {
        let Self { fp8_e4m3, bf16 } = self;

        PairedFp8E4m3AndBf16Projections {
            fp8_e4m3: fp8_e4m3.resolve(counts),
            bf16,
        }
    }
}

impl PairedFp8E4m3AndBf16Projections {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        ProjectionLaunchShape::of_output_columns(
            PAIRED_FP8_E4M3_AND_BF16_KERNEL_SELECTOR,
            self.fp8_e4m3_tile_columns_then_bf16_columns(
                PROJECTION_TILE.mma_output_columns_per_warp,
            ),
            self.row_tiling(),
        )
        .fixed_shape
    }

    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        ProjectionLaunchShape {
            kernels: PAIRED_FP8_E4M3_AND_BF16_KERNEL_SELECTOR,
            fixed_shape,
        }
        .planned_launch(
            self.fp8_e4m3.row_count,
            self.fp8_e4m3.input_column_count,
            self.fp8_e4m3_tile_columns_then_bf16_columns(
                PROJECTION_TILE
                    .mma_large_row_grid_tile_staged_by_tma
                    .columns,
            ),
        )
    }

    pub(crate) fn tensor_maps(
        &self,
        mut found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        ) -> Result<
            CudaTensorMap,
            DenseProjectionKernelsError,
        >,
    ) -> Result<PairedProjectionTensorMaps, DenseProjectionKernelsError> {
        self.fp8_e4m3
            .tensor_maps(&mut found_or_encoded_tensor_map)
            .and_then(|fp8_e4m3| {
                self.fp8_e4m3
                    .input_column_count
                    .checked_mul(BF16_ELEMENT_BYTES)
                    .ok_or(DenseProjectionKernelsError::PairedBf16RowBytesExceedU32 {
                        input_column_count: self.fp8_e4m3.input_column_count,
                    })
                    .and_then(|bf16_row_bytes| {
                        RowGridOperandTensorMaps::of_operand_rows(
                            self.bf16.input_rows,
                            self.bf16.weight,
                            bf16_row_bytes,
                            &mut found_or_encoded_tensor_map,
                        )
                    })
                    .map(|bf16| PairedProjectionTensorMaps { fp8_e4m3, bf16 })
            })
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.bf16_linear_rows()
            .validate_projection(PAIRED_BF16_PROJECTION_KIND, fixed_shape)
            .and_then(|()| {
                self.fp8_e4m3
                    .validate_buffers_reported_as(PAIRED_FP8_E4M3_SPLIT_OUTPUT_BUFFER_NAMES)
            })
    }

    const fn bf16_linear_rows(&self) -> LinearRows {
        let PairedBf16Projection {
            input_rows,
            weight,
            output_column_count,
            output_rows,
        } = self.bf16;

        LinearRows {
            input_rows,
            weight,
            row_count: self.fp8_e4m3.row_count,
            input_column_count: self.fp8_e4m3.input_column_count,
            output_column_count,
            output_rows,
        }
    }

    fn fp8_e4m3_tile_columns_then_bf16_columns(&self, columns_per_tile: u32) -> NonZeroU32 {
        self.bf16.output_column_count.saturating_add(
            self.fp8_e4m3
                .output_segments
                .output_column_count()
                .get()
                .div_ceil(columns_per_tile)
                .saturating_mul(columns_per_tile),
        )
    }

    fn row_tiling(&self) -> RowTiling {
        let column_count = self
            .fp8_e4m3_tile_columns_then_bf16_columns(PROJECTION_TILE.mma_output_columns_per_warp);

        match (
            ProjectionOperandAlignment {
                input_rows: self.fp8_e4m3.input_rows.code_rows,
                weight: self.fp8_e4m3.weight.code_rows,
                input_column_count: self.fp8_e4m3.input_column_count,
                output_column_count: column_count,
            }
            .row_tiling(FP8_E4M3_LINEAR_ROWS_KIND),
            ProjectionOperandAlignment {
                input_rows: self.bf16.input_rows,
                weight: self.bf16.weight,
                input_column_count: self.fp8_e4m3.input_column_count,
                output_column_count: column_count,
            }
            .row_tiling(PAIRED_BF16_PROJECTION_KIND),
        ) {
            (row_tiling @ RowTiling::Available { .. }, RowTiling::Available { .. }) => row_tiling,
            (RowTiling::Unavailable, _) | (_, RowTiling::Unavailable) => RowTiling::Unavailable,
        }
    }
}

impl<TCount> WithoutBuffers for PairedFp8E4m3AndBf16Projections<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            fp8_e4m3: self.fp8_e4m3.without_buffers(),
            bf16: self.bf16.without_buffers(),
        }
    }
}
