use std::io;
use std::time::Duration;

use thiserror::Error;

use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_json::tokenizer_json_error::TokenizerJsonError;

use crate::failed_trial::FailedTrial;

#[derive(Debug, Error)]
pub enum ModelTrialsError {
    #[error("the checkpoint of {served_model_id} cannot be provisioned")]
    CheckpointNotProvisioned {
        served_model_id: &'static str,
        #[source]
        source: HuggingFaceDownloadError,
    },
    #[error("trial {trial_name} names {served_model_id}, which is not a supported model")]
    ModelNotSupported {
        trial_name: &'static str,
        served_model_id: &'static str,
    },
    #[cfg(feature = "cuda")]
    #[error("the asynchronous runtime of the served trials of {served_model_id} cannot be built")]
    RuntimeNotBuildable {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the arguments of the model trials cannot be parsed")]
    ArgumentsNotParsed(#[source] clap::Error),
    #[cfg(feature = "cuda")]
    #[error(
        "the served trials of {served_model_id} failed, and so did interrupting its mist serve process afterwards: {interrupt_error}"
    )]
    TrialsErroredAndInterruptFailed {
        served_model_id: &'static str,
        #[source]
        trials_error: Box<Self>,
        interrupt_error: Box<Self>,
    },
    #[cfg(feature = "cuda")]
    #[error("no local address can be reserved to serve {served_model_id} at")]
    ServingAddressNotReserved {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the interrupt of the mist serve process of {served_model_id} cannot be sent")]
    ServingInterruptNotSent {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "the kill command that interrupts the mist serve process of {served_model_id} exited with {kill_status}"
    )]
    ServingInterruptCommandFailed {
        served_model_id: &'static str,
        kill_status: std::process::ExitStatus,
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
        "the mist serve process of {served_model_id} announced {announcement:?} instead of serving it"
    )]
    UnexpectedServingAnnouncement {
        served_model_id: &'static str,
        announcement: String,
    },
    #[cfg(feature = "cuda")]
    #[error("the mist serve process of {served_model_id} exited with {exit_status}")]
    ServingProcessFailed {
        served_model_id: &'static str,
        exit_status: std::process::ExitStatus,
    },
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
    #[error("the tokenizer file of {served_model_id} cannot be read")]
    TokenizerJsonNotRead {
        served_model_id: &'static str,
        #[source]
        source: TokenizerJsonError,
    },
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
