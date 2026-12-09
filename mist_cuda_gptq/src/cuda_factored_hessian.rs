use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::sweep_gptq_column_block::SweepGptqColumnBlock;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_gptq_hessian_conditioning::act_order_column_major_weights::ActOrderColumnMajorWeights;
use mist_gptq_hessian_conditioning::constants::GPTQ_BLOCK_COLUMNS;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

use crate::cuda_gptq_error::CudaGptqError;
use crate::cuda_gptq_regions::CudaGptqRegions;

#[derive(Clone, Copy, Debug)]
struct GptqSweepShape {
    row_count: NonZeroU32,
    scales_per_row: NonZeroU32,
    columns_per_scale: NonZeroU32,
}

#[derive(Debug)]
pub struct CudaFactoredHessian<'solver> {
    pub(crate) kernels: &'solver CudaGptqKernels,
    pub(crate) device: &'solver CudaDevice,
    pub(crate) problem: &'solver GptqProblem,
    pub(crate) regions: &'solver mut CudaGptqRegions<CudaDeviceRegion>,
    pub(crate) column_count: NonZeroU32,
}

impl CudaFactoredHessian<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaGptqError`] of weights with another column count than the Hessian, of a grid without one scale per row block, of weights that do not fit the arena, or of a sweep the device cannot run.
    pub fn quantized_codes(
        &self,
        act_order_column_major_weights: &ActOrderColumnMajorWeights,
        grid: &WeightQuantizationGrid<'_>,
    ) -> Result<Vec<u8>, CudaGptqError> {
        let device = self.device;
        let weight_count = act_order_column_major_weights.values().len();

        self.sweep_shape(act_order_column_major_weights, grid)
            .and_then(|sweep_shape| {
                device
                    .copy_to_device(
                        &self.regions.unswept_weights_and_swept_errors,
                        0,
                        &F32Dtype.encode_from_f32(act_order_column_major_weights.values()),
                    )
                    .map_err(CudaGptqError::WeightsNotUploaded)
                    .and_then(|()| {
                        device
                            .zero_memory(&self.regions.pending_updates)
                            .map_err(CudaGptqError::PendingUpdatesNotZeroed)
                    })
                    .and_then(|()| {
                        device
                            .copy_to_device(
                                &self.regions.group_scales,
                                0,
                                &F32Dtype.encode_from_f32(grid.group_scales),
                            )
                            .map_err(CudaGptqError::GroupScalesNotUploaded)
                    })
                    .and_then(|()| self.sweep_blocks(sweep_shape, grid))
            })
            .and_then(|()| {
                let mut codes = vec![0_u8; weight_count];

                device
                    .copy_from_device(&self.regions.codes, 0, &mut codes)
                    .map_err(CudaGptqError::CodesNotDownloaded)
                    .map(|()| codes)
            })
    }

    fn sweep_blocks(
        &self,
        GptqSweepShape {
            row_count,
            scales_per_row,
            columns_per_scale,
        }: GptqSweepShape,
        &WeightQuantizationGrid { element_format, .. }: &WeightQuantizationGrid<'_>,
    ) -> Result<(), CudaGptqError> {
        let column_count = self.column_count;
        let regions = &*self.regions;
        let block_columns = NonZeroU32::from(GPTQ_BLOCK_COLUMNS);

        (0..column_count.get())
            .step_by(usize::from(GPTQ_BLOCK_COLUMNS.get()))
            .rev()
            .try_for_each(|block_start| {
                let block_end = block_columns.saturating_add(block_start).min(column_count);

                self.kernels
                    .sweep_gptq_column_block(
                        self.device,
                        SweepGptqColumnBlock {
                            hessian_upper_cholesky_factor: regions.hessian_upper_cholesky_factor,
                            column_count,
                            row_count,
                            block_start,
                            block_end,
                            unswept_weights_and_swept_errors: regions
                                .unswept_weights_and_swept_errors,
                            pending_updates: regions.pending_updates,
                            group_scales: regions.group_scales,
                            scales_per_row,
                            columns_per_scale,
                            column_of_each_position: regions.column_of_each_position,
                            codes: regions.codes,
                            element_format,
                        },
                    )
                    .map_err(CudaGptqError::GptqBlockNotSwept)
                    .and_then(|()| {
                        NonZeroU32::new(block_start).map_or(Ok(()), |block_start| {
                            self.kernels
                                .accumulate_gptq_block_errors_into_pending_updates(
                                    self.device,
                                    AccumulateGptqBlockErrorsIntoPendingUpdates {
                                        hessian_upper_cholesky_factor: regions
                                            .hessian_upper_cholesky_factor,
                                        column_count,
                                        row_count,
                                        block_start,
                                        block_end,
                                        unswept_weights_and_swept_errors: regions
                                            .unswept_weights_and_swept_errors,
                                        pending_updates: regions.pending_updates,
                                    },
                                )
                                .map_err(CudaGptqError::PendingUpdatesNotAccumulated)
                        })
                    })
            })
    }

    fn sweep_shape(
        &self,
        act_order_column_major_weights: &ActOrderColumnMajorWeights,
        &WeightQuantizationGrid {
            group_scales,
            scales_per_row: grid_scales_per_row,
            columns_per_scale,
            ..
        }: &WeightQuantizationGrid<'_>,
    ) -> Result<GptqSweepShape, CudaGptqError> {
        let hessian_column_count = self.problem.column_count.get();
        let weight_column_count = act_order_column_major_weights.input_column_count().get();
        let group_scale_count = group_scales.len();
        let scales_per_row = grid_scales_per_row.get();

        (weight_column_count == hessian_column_count)
            .then_some(act_order_column_major_weights.output_row_count())
            .ok_or(CudaGptqError::WeightColumnsDifferFromHessian {
                weight_column_count,
                hessian_column_count,
            })
            .and_then(|nonzero_row_count| {
                let row_count = nonzero_row_count.get();

                (row_count.checked_mul(scales_per_row) == Some(group_scale_count))
                    .then_some(nonzero_row_count)
                    .ok_or(CudaGptqError::GroupScaleCountNotScalesPerRowTimesRows {
                        group_scale_count,
                        row_count,
                        scales_per_row,
                    })
            })
            .and_then(|row_count| {
                NonZeroU32::try_from(row_count).map_err(CudaGptqError::RowCountExceedsU32)
            })
            .and_then(|row_count| {
                NonZeroU32::try_from(grid_scales_per_row)
                    .map_err(CudaGptqError::ScalesPerRowExceedsU32)
                    .and_then(|scales_per_row| {
                        NonZeroU32::try_from(columns_per_scale)
                            .map_err(CudaGptqError::ColumnsPerScaleExceedsU32)
                            .map(|columns_per_scale| GptqSweepShape {
                                row_count,
                                scales_per_row,
                                columns_per_scale,
                            })
                    })
            })
    }
}
