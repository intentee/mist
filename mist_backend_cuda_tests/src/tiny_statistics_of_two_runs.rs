use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

use crate::constants::TINY_CALIBRATION_TOKEN_IDS;
use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_activation_rows::tiny_activation_rows;
use crate::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use crate::tiny_downloaded_statistics::TinyDownloadedStatistics;
use crate::tiny_downloaded_statistics_and_returned_kernels::TinyDownloadedStatisticsAndReturnedKernels;
use crate::tiny_single_layer_statistics_setup::TinySingleLayerStatisticsSetup;
use crate::tiny_statistic_widths::TinyStatisticWidths;
use crate::tiny_synthetic_shard::TinySyntheticShard;

#[derive(Debug)]
pub struct TinyStatisticsOfTwoRuns {
    pub first_run: Vec<TinyDownloadedStatistics>,
    pub second_run: Vec<TinyDownloadedStatistics>,
}

impl TinyStatisticsOfTwoRuns {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of a shard, device, single-layer backend or step that cannot be set up or run.
    pub fn measured(
        architecture: &dyn ModelArchitecture,
        embedding_tensor_name: &str,
        widths: TinyStatisticWidths,
        layer_count: usize,
    ) -> Result<Self, CudaBackendTestsError> {
        let contents =
            TinySyntheticShard::calibrated_to_unit_activation_absmax().contents(architecture)?;
        let shard =
            WrittenShard::write(&contents).map_err(CudaBackendTestsError::ShardNotWritten)?;
        let model_weights =
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(architecture, &[shard.path])
                .map_err(CudaBackendTestsError::CheckpointNotValidated)
                .and_then(|checkpoint| {
                    CudaModelWeights::of_architecture(architecture, checkpoint)
                        .map_err(CudaBackendTestsError::ModelWeightsNotDescribable)
                })?;
        let serving = tiny_cuda_backend_of_contents(architecture, &contents)?;
        let whole_model_bytes_per_kv_page = serving.profile().memory_footprint.bytes_per_kv_page;
        let kernels = serving
            .unload()
            .map_err(CudaBackendTestsError::BackendNotClosed)?;
        let token_ids: Vec<u32> = TINY_CALIBRATION_TOKEN_IDS.concat();
        let activation_rows = usize::try_from(widths.hidden.get())
            .map_err(CudaBackendTestsError::EmbeddingWidthExceedsUsize)
            .and_then(|hidden| {
                tiny_activation_rows(
                    &contents,
                    embedding_tensor_name,
                    hidden.saturating_mul(size_of::<u16>()),
                    &token_ids,
                )
            })?;
        let activation_row_count = u32::try_from(token_ids.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(CudaBackendTestsError::ActivationRowCountZeroOrExceedsU32)?;
        let store = kernels
            .device()
            .allocate_memory(activation_rows.len())
            .map_err(CudaBackendTestsError::ActivationStoreNotAllocated)?;

        kernels
            .device()
            .copy_to_device(&store, 0, &activation_rows)
            .map_err(CudaBackendTestsError::ActivationStoreNotWritten)?;

        let statistics_setup = TinySingleLayerStatisticsSetup {
            model_weights: &model_weights,
            placement: CudaActivationStoreAndKvPageSize {
                activation_store: *store,
                whole_model_bytes_per_kv_page,
            },
            activation_row_count,
            widths,
        };
        let mut store_indices = 0_u32..;
        let store_indices_of_sequences: Vec<Vec<u32>> = TINY_CALIBRATION_TOKEN_IDS
            .iter()
            .map(|sequence| store_indices.by_ref().take(sequence.len()).collect())
            .collect();
        let mut runs = Self {
            first_run: Vec::new(),
            second_run: Vec::new(),
        };
        let kernels = (0..layer_count).try_fold(kernels, |kernels, layer_index| {
            statistics_setup
                .calibration_statistics_of_backend_steps(
                    kernels,
                    layer_index,
                    vec![store_indices_of_sequences.clone()],
                )
                .and_then(
                    |TinyDownloadedStatisticsAndReturnedKernels {
                         kernels,
                         statistics,
                     }| {
                        runs.first_run.push(statistics);

                        statistics_setup.calibration_statistics_of_backend_steps(
                            kernels,
                            layer_index,
                            vec![store_indices_of_sequences.clone()],
                        )
                    },
                )
                .map(
                    |TinyDownloadedStatisticsAndReturnedKernels {
                         kernels,
                         statistics,
                     }| {
                        runs.second_run.push(statistics);

                        kernels
                    },
                )
        })?;

        kernels
            .device()
            .free_memory(store)
            .map_err(CudaBackendTestsError::ActivationStoreNotFreed)
            .and_then(|()| {
                kernels
                    .unload()
                    .map(drop)
                    .map_err(CudaBackendTestsError::KernelsNotUnloaded)
            })
            .map(|()| runs)
    }
}
