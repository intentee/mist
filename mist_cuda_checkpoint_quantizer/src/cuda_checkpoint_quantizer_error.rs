use std::io;
use std::path::PathBuf;

use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;
use mist_cuda_shard_quantization::cuda_shard_quantization_error::CudaShardQuantizationError;
use mist_cuda_single_layer_streaming::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_kev::kev_error::KevError;
use mist_kev_suite_records::kev_suite_records_error::KevSuiteRecordsError;
use mist_quantization_fidelity::quantization_fidelity_error::QuantizationFidelityError;
use mist_quantization_plan::quantization_plan_error::QuantizationPlanError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

#[derive(Debug, Error)]
pub enum CudaCheckpointQuantizerError {
    #[error(
        "the checkpoint directory {} exists already; `mist quantize` writes a new one",
        path.display()
    )]
    CheckpointDirectoryExists { path: PathBuf },
    #[error("the checkpoint directory {} cannot be inspected", path.display())]
    CheckpointDirectoryNotInspectable {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error(
        "the checkpoint directory {} has no parent directory to write next to",
        path.display()
    )]
    CheckpointDirectoryWithoutParent { path: PathBuf },
    #[error(
        "the written checkpoint {} cannot be moved to {}",
        written.display(),
        checkpoint_directory.display()
    )]
    WrittenCheckpointNotMoved {
        written: PathBuf,
        checkpoint_directory: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the activation store of the calibration and evaluation rows cannot be gathered")]
    ActivationStoreNotGathered(#[source] CudaSingleLayerStreamingError),
    #[error("the activation store cannot be released")]
    ActivationStoreNotReleased(#[source] CudaSingleLayerStreamingError),
    #[error("the Decision-2.0 codec cannot be read")]
    Decision2CodecNotReadable(#[source] Decision2Error),
    #[error("a record cannot be rendered by the Decision-2.0 codec")]
    Decision2RecordNotRendered(#[source] Decision2Error),
    #[error("the Decision-2.0 codec cannot advance a record with its readouts")]
    Decision2ReadoutsNotAdvanced(#[source] Decision2Error),
    #[error("the source files hold no single decision records file of a role")]
    DecisionRecordsNotLocated(#[source] CheckpointFilePathsError),
    #[error("the decision records cannot be read")]
    DecisionRecordsNotReadable(#[source] KevSuiteRecordsError),
    #[error("distinct evaluation request {decision_request_index} is not decided in one round")]
    DecisionNotCompletedInOneRound { decision_request_index: usize },
    #[error("the device cannot be closed")]
    DeviceNotClosed(#[source] CudaDriverError),
    #[error(
        "the readouts of distinct rows request {rows_request_index}, rendered from distinct evaluation request {decision_request_index}, are missing"
    )]
    EvaluationReadoutsMissing {
        decision_request_index: usize,
        rows_request_index: usize,
    },
    #[error(
        "the scores of distinct evaluation request {decision_request_index}, which record {record_index} repeats, are missing"
    )]
    ScoresOfEvaluationRecordMissing {
        record_index: usize,
        decision_request_index: usize,
    },
    #[error("the device cannot be opened to quantize on")]
    DeviceNotOpened(#[source] CudaServingDeviceError),
    #[error(transparent)]
    DeviceReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
    #[error("the fidelity of the quantized decisions cannot be measured")]
    FidelityNotMeasured(#[source] QuantizationFidelityError),
    #[error("the fidelity of the quantized decisions cannot be reported")]
    FidelityNotReported(#[source] io::Error),
    #[error("the source file {source_path} cannot be copied to {path}")]
    FileNotCopied {
        source_path: PathBuf,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the Kev codec cannot advance a record with its readouts")]
    KevReadoutsNotAdvanced(#[source] KevError),
    #[error("the kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] CudaKernelsError),
    #[error("the Kev codec cannot be read")]
    KevCodecNotReadable(#[source] KevError),
    #[error("a record cannot be rendered by the Kev codec")]
    KevRecordNotRendered(#[source] KevError),
    #[error("{served_model_id} is published, not quantized by `mist quantize`")]
    ModelHasNoQuantizedCheckpoint { served_model_id: &'static str },
    #[error("the quantization plan cannot be derived from the source and quantized architectures")]
    PlanNotDerived(#[source] QuantizationPlanError),
    #[error("the files of the quantized checkpoint cannot be located in its directory")]
    QuantizedCheckpointNotLocated(#[source] CheckpointFilePathsError),
    #[error("the model cannot be quantized")]
    QuantizationNotRun(#[source] CudaShardQuantizationError),
    #[error(
        "the step capacity of the single-layer backends cannot be derived from the model's declared context"
    )]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the KV page of the whole source model cannot be sized")]
    SourceWholeModelKvPageNotSized(#[source] CudaBackendError),
    #[error("the KV page of the whole quantized model cannot be sized")]
    TargetWholeModelKvPageNotSized(#[source] CudaBackendError),
    #[error("the source checkpoint does not validate against its architecture")]
    SourceCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error(
        "the source checkpoint does not hold one file of a role the quantized checkpoint copies"
    )]
    SourceCheckpointRoleNotExactlyOneFile(#[source] CheckpointFilePathsError),
    #[error("no temporary checkpoint directory can be created in {}", parent.display())]
    TemporaryDirectoryNotCreated {
        parent: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the quantized checkpoint declares {weights_shard_count} weights shards, not one")]
    WeightsShardNotExactlyOne { weights_shard_count: usize },
}
