use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use tempfile::TempDir;

use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_shard_quantization::cuda_evaluation_readouts::CudaEvaluationReadouts;
use mist_cuda_shard_quantization::cuda_shard_quantization::CudaShardQuantization;
use mist_cuda_single_layer_streaming::cuda_activation_store_of_requests::CudaActivationStoreOfRequests;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_model_variant::model_variant::ModelVariant;
use mist_quantization_plan::quantization_plan::QuantizationPlan;

use crate::constants::TINY_QUANTIZATION_MEMORY_BUDGET_BYTES;
use crate::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use crate::tiny_quantization_source::TinyQuantizationSource;
use crate::tiny_quantization_target::TinyQuantizationTarget;

#[derive(Debug)]
pub struct TinyQuantizedShard {
    pub directory: TempDir,
    pub path: PathBuf,
    pub reference_readout_vectors_of_each_evaluation_request: Vec<Vec<DecisionRowReadoutVectors>>,
    pub quantized_readout_vectors_of_each_evaluation_request: Vec<Vec<DecisionRowReadoutVectors>>,
}

impl TinyQuantizedShard {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationTestsError`] of a source shard, device or quantization that cannot be set up or run.
    pub fn quantized(
        TinyQuantizationSource {
            architecture,
            checkpoint,
            ..
        }: &TinyQuantizationSource,
        target: &TinyQuantizationTarget,
        calibration_requests: &[DecisionRowsRequest],
        evaluation_requests: &[DecisionRowsRequest],
        interrupted: &AtomicBool,
    ) -> Result<Self, CudaShardQuantizationTestsError> {
        let plan = QuantizationPlan::of_architectures(architecture, target.architecture())
            .map_err(CudaShardQuantizationTestsError::PlanNotDerived)?;
        let whole_model_bytes_per_kv_page = |layout| {
            ReservedCudaBackend::whole_model_bytes_per_kv_page(layout, target.max_context_tokens())
                .map_err(CudaShardQuantizationTestsError::WholeModelKvPageNotSized)
        };
        let source_whole_model_bytes_per_kv_page =
            whole_model_bytes_per_kv_page(&plan.source_layout)?;
        let target_whole_model_bytes_per_kv_page =
            whole_model_bytes_per_kv_page(&plan.target_layout)?;
        let directory =
            TempDir::new().map_err(CudaShardQuantizationTestsError::OutputDirectoryNotCreated)?;
        let path = directory.path().join("model.safetensors");
        let kernels = CudaDevice::open(0)
            .map_err(CudaShardQuantizationTestsError::DeviceNotOpened)
            .and_then(|device| {
                CudaKernels::load(device).map_err(CudaShardQuantizationTestsError::KernelsNotLoaded)
            })?;
        let CudaActivationStoreOfRequests { store, requests } =
            CudaActivationStoreOfRequests::gathered(
                &kernels,
                &plan.source_layout.embedding,
                checkpoint,
                &[
                    calibration_requests,
                    evaluation_requests,
                    evaluation_requests,
                ]
                .concat(),
            )
            .map_err(CudaShardQuantizationTestsError::ActivationStoreNotGathered)?;
        let mut store_row_requests = requests.into_iter();
        let calibration_store_requests: Vec<DecisionRowsRequest> = store_row_requests
            .by_ref()
            .take(calibration_requests.len())
            .collect();
        let reference_evaluation_store_requests: Vec<DecisionRowsRequest> = store_row_requests
            .by_ref()
            .take(evaluation_requests.len())
            .collect();
        let quantized_evaluation_store_requests: Vec<DecisionRowsRequest> =
            store_row_requests.collect();

        CudaShardQuantization {
            plan: &plan,
            source_checkpoint: checkpoint,
            target_variant: target,
            store: &store,
            calibration_requests: &calibration_store_requests,
            reference_evaluation_requests: &reference_evaluation_store_requests,
            quantized_evaluation_requests: &quantized_evaluation_store_requests,
            source_whole_model_bytes_per_kv_page,
            target_whole_model_bytes_per_kv_page,
            output_shard_path: &path,
            memory_budget_bytes: TINY_QUANTIZATION_MEMORY_BUDGET_BYTES,
            interrupted,
        }
        .quantize_and_read_out_evaluation_requests(kernels)
        .map_err(CudaShardQuantizationTestsError::QuantizationNotRun)
        .and_then(
            |CudaEvaluationReadouts {
                 kernels,
                 reference_readout_vectors_of_each_request:
                     reference_readout_vectors_of_each_evaluation_request,
                 quantized_readout_vectors_of_each_request:
                     quantized_readout_vectors_of_each_evaluation_request,
             }| {
                store
                    .released(kernels.device())
                    .map_err(CudaShardQuantizationTestsError::ActivationStoreNotReleased)
                    .and_then(|()| {
                        kernels
                            .unload()
                            .map_err(CudaShardQuantizationTestsError::KernelsNotUnloaded)
                    })
                    .map(|_| Self {
                        directory,
                        path,
                        reference_readout_vectors_of_each_evaluation_request,
                        quantized_readout_vectors_of_each_evaluation_request,
                    })
            },
        )
    }

    /// # Errors
    ///
    /// Returns [`CudaShardQuantizationTestsError::OutputShardNotRead`] when the shard cannot be read.
    pub fn bytes(&self) -> Result<Vec<u8>, CudaShardQuantizationTestsError> {
        fs::read(&self.path).map_err(CudaShardQuantizationTestsError::OutputShardNotRead)
    }
}
