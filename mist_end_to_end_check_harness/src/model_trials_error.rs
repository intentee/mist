use std::io;
#[cfg(feature = "cuda")]
use std::num::TryFromIntError;
use std::time::Duration;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_cli_machine_readable_status_lines::mist_command_announcement_error::MistCommandAnnouncementError;
#[cfg(feature = "cuda")]
use mist_cuda_catalogued_model_http_server_tests::served_model_error::ServedModelError;
#[cfg(feature = "cuda")]
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_resolved_checkpoint_files::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::failed_trial::FailedTrial;

#[derive(Debug, Error)]
pub enum ModelTrialsError {
    #[error("the checkpoint of {served_model_id} cannot be provisioned")]
    CheckpointNotProvisioned {
        served_model_id: &'static str,
        #[source]
        source: HuggingFaceDownloadError,
    },
    #[cfg(feature = "cuda")]
    #[error("the checkpoint of {served_model_id} cannot be quantized")]
    CheckpointQuantizationFailed {
        served_model_id: &'static str,
        #[source]
        source: Box<CudaCheckpointQuantizerError>,
    },
    #[cfg(feature = "cuda")]
    #[error("quantized model {served_model_id} has no quantization fidelity trial")]
    QuantizedModelWithoutQuantizationFidelityTrial { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("{served_model_id} cannot be served")]
    ServedModelNotStarted {
        served_model_id: &'static str,
        #[source]
        source: Box<ServedModelError>,
    },
    #[error("trial {trial_name} names {served_model_id}, which is not a supported model")]
    ModelNotSupported {
        trial_name: &'static str,
        served_model_id: &'static str,
    },
    #[cfg(feature = "cuda")]
    #[error("the temporary directory to quantize {served_model_id} into cannot be created")]
    QuantizationDirectoryNotCreated {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the temporary directory {served_model_id} was quantized into cannot be removed")]
    QuantizationDirectoryNotRemoved {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the asynchronous runtime of the served trials of {served_model_id} cannot be built")]
    RuntimeNotBuildable {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the served trials of {served_model_id} failed, and so did shutting down its served model afterwards: {shutdown_error}"
    )]
    TrialsErroredAndShutdownFailed {
        served_model_id: &'static str,
        #[source]
        trials_error: Box<Self>,
        shutdown_error: Box<Self>,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the device trials of {served_model_id} failed, and so did removing its quantized checkpoint afterwards: {removal_error}"
    )]
    TrialsErroredAndQuantizedCheckpointNotRemoved {
        served_model_id: &'static str,
        #[source]
        trials_error: Box<Self>,
        removal_error: Box<Self>,
    },
    #[cfg(feature = "cuda")]
    #[error("the served model of {served_model_id} cannot be shut down")]
    ServedModelNotShutDown {
        served_model_id: &'static str,
        #[source]
        source: Box<ServedModelError>,
    },
    #[cfg(feature = "cuda")]
    #[error("the interrupt of the mist serve process of {served_model_id} cannot be sent")]
    ServingInterruptNotSent {
        served_model_id: &'static str,
        #[source]
        source: rustix::io::Errno,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the loading announcement of the mist serve process of {served_model_id} cannot be read"
    )]
    LoadingAnnouncementNotRead {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the mist serve process of {served_model_id} announced {announcement:?} instead of loading it"
    )]
    UnexpectedLoadingAnnouncement {
        served_model_id: &'static str,
        announcement: String,
    },
    #[cfg(feature = "cuda")]
    #[error("the announcement of the mist serve process of {served_model_id} cannot be read")]
    ServingAnnouncementNotRead {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the serving announcement of the mist serve process of {served_model_id} cannot be parsed"
    )]
    ServingAnnouncementNotParsed {
        served_model_id: &'static str,
        #[source]
        source: MistCommandAnnouncementError,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the mist serve process of {served_model_id} ended before announcing that it serves the model"
    )]
    ServingAnnouncementMissing { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error(
        "the mist serve process of {served_model_id} ended before announcing that it loads the model"
    )]
    LoadingAnnouncementMissing { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} was already awaited")]
    ServingProcessAlreadyAwaited { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error(
        "the process id {process_id} of the mist serve process of {served_model_id} does not fit i32"
    )]
    ServingProcessIdExceedsI32 {
        served_model_id: &'static str,
        process_id: u32,
        #[source]
        source: TryFromIntError,
    },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} has process id 0")]
    ServingProcessIdZero { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} cannot be spawned")]
    ServingProcessNotSpawned {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} cannot be stopped")]
    ServingProcessExitNotAwaited {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} has no standard output to announce on")]
    ServingProcessStdoutNotPiped { served_model_id: &'static str },
    #[error("supported model {served_model_id} has no checkpoint trial")]
    SupportedModelWithoutCheckpointTrial { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("supported model {served_model_id} has no served trial")]
    SupportedModelWithoutServedTrial { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error(
        "the provisioned checkpoint of {served_model_id} is still shared with a checkpoint trial"
    )]
    ProvisionedCheckpointStillShared { served_model_id: &'static str },
    #[error("the tokenizer of {served_model_id} cannot be opened")]
    TokenizerNotOpened {
        served_model_id: &'static str,
        #[source]
        source: TokenizerError,
    },
    #[error("the checkpoint of {served_model_id} does not hold exactly one tokenizer")]
    TokenizerNotExactlyOneFile {
        served_model_id: &'static str,
        #[source]
        source: CheckpointFilePathsError,
    },
    #[error("trial {trial_name} of {served_model_id} ran past its time limit of {time_limit:?}")]
    TrialOverTimeLimit {
        served_model_id: &'static str,
        trial_name: &'static str,
        time_limit: Duration,
    },
    #[error("the thread of trial {trial_name} cannot be spawned")]
    TrialThreadNotSpawned {
        trial_name: &'static str,
        #[source]
        source: io::Error,
    },
    #[error("trials failed: {failed_trials:?}")]
    TrialsFailed { failed_trials: Vec<FailedTrial> },
}
