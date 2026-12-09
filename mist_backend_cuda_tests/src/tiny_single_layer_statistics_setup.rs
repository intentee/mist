use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_arena_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_calibration_statistics::TinyCalibrationStatistics;
use crate::tiny_downloaded_statistics_and_returned_kernels::TinyDownloadedStatisticsAndReturnedKernels;
use crate::tiny_prefill_sequences::no_readout;
use crate::tiny_prefill_sequences::tiny_prefill_sequences;
use crate::tiny_single_layer_backend::tiny_single_layer_backend;
use crate::tiny_statistic_widths::TinyStatisticWidths;

#[derive(Clone, Copy)]
pub struct TinySingleLayerStatisticsSetup<'model> {
    pub model_weights: &'model CudaModelWeights,
    pub activation_store_and_kv_page_size: CudaActivationStoreAndKvPageSize,
    pub activation_row_count: NonZeroU32,
    pub widths: TinyStatisticWidths,
}

impl TinySingleLayerStatisticsSetup<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of statistics, a backend or a step the device cannot set up or run.
    pub fn calibration_statistics_of_backend_steps(
        &self,
        kernels: KernelFamilies,
        layer_index: usize,
        steps: Vec<Vec<Vec<u32>>>,
    ) -> Result<TinyDownloadedStatisticsAndReturnedKernels, CudaBackendTestsError> {
        let TinyStatisticWidths {
            hidden,
            token_mixer_output_projection_input,
            down_projection_input,
        } = self.widths;
        let statistics = TinyCalibrationStatistics::zeroed(
            kernels.device(),
            hidden,
            token_mixer_output_projection_input,
            down_projection_input,
        )?;
        let mut backend = tiny_single_layer_backend(
            kernels,
            self.model_weights,
            layer_index,
            self.activation_row_count,
            CudaForwardPassPurpose::CalibrationStatistics {
                activation_store_and_kv_page_size: self.activation_store_and_kv_page_size,
                statistics: statistics.regions(),
            },
        )?;

        steps.into_iter().try_for_each(|token_ids_of_sequences| {
            tiny_prefill_sequences(&backend.profile(), token_ids_of_sequences, no_readout).and_then(
                |sequences| {
                    backend
                        .run_step(&BackendStep { sequences })
                        .map(drop)
                        .map_err(CudaBackendTestsError::StepNotRun)
                },
            )
        })?;

        let kernels = backend
            .unload()
            .map_err(CudaBackendTestsError::BackendNotClosed)?;

        statistics
            .downloaded(kernels.device())
            .and_then(|downloaded| {
                statistics.freed(kernels.device()).map(|()| {
                    TinyDownloadedStatisticsAndReturnedKernels {
                        kernels,
                        statistics: downloaded,
                    }
                })
            })
    }
}
