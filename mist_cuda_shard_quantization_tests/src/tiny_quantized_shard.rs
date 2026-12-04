use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use tempfile::TempDir;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_shard_quantization::cuda_quantized_shard::CudaQuantizedShard;
use mist_cuda_shard_quantization::cuda_shard_quantization::CudaShardQuantization;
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
        calibration_requests: &[DecisionRowsRequest],
        interrupted: &AtomicBool,
    ) -> Result<Self, CudaShardQuantizationTestsError> {
        let target = TinyQuantizationTarget::default();
        let plan = QuantizationPlan::of_architectures(architecture, target.architecture())
            .map_err(CudaShardQuantizationTestsError::PlanNotDerived)?;
        let directory =
            TempDir::new().map_err(CudaShardQuantizationTestsError::OutputDirectoryNotCreated)?;
        let path = directory.path().join("model.safetensors");
        let kernels = CudaDevice::open(0)
            .map_err(CudaShardQuantizationTestsError::DeviceNotOpened)
            .and_then(|device| {
                CudaKernels::load(device).map_err(CudaShardQuantizationTestsError::KernelsNotLoaded)
            })?;

        CudaShardQuantization {
            plan: &plan,
            source_checkpoint: checkpoint,
            target_variant: &target,
            calibration_requests,
            output_shard_path: &path,
            memory_budget_bytes: TINY_QUANTIZATION_MEMORY_BUDGET_BYTES,
            interrupted,
        }
        .run(kernels)
        .map_err(CudaShardQuantizationTestsError::QuantizationNotRun)
        .and_then(|CudaQuantizedShard { kernels, .. }| {
            kernels
                .unload()
                .map(drop)
                .map_err(CudaShardQuantizationTestsError::KernelsNotUnloaded)
        })
        .map(|()| Self { directory, path })
    }

    /// # Errors
    ///
    /// Returns [`CudaShardQuantizationTestsError::OutputShardNotRead`] when the shard cannot be read.
    pub fn bytes(&self) -> Result<Vec<u8>, CudaShardQuantizationTestsError> {
        fs::read(&self.path).map_err(CudaShardQuantizationTestsError::OutputShardNotRead)
    }
}
