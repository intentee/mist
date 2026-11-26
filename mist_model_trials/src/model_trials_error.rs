use std::io;
use std::time::Duration;

use thiserror::Error;

use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
#[cfg(feature = "cuda")]
use mist_cuda_model_server_tests::served_model_error::ServedModelError;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_document::tokenizer_document_error::TokenizerDocumentError;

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
    RuntimeNotBuilt {
        served_model_id: &'static str,
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("{served_model_id} cannot be served for its trials")]
    ServedModelNotStarted {
        served_model_id: &'static str,
        #[source]
        source: Box<ServedModelError>,
    },
    #[cfg(feature = "cuda")]
    #[error("{served_model_id} did not shut down cleanly after its trials")]
    ServedModelNotShutDown {
        served_model_id: &'static str,
        #[source]
        source: Box<ServedModelError>,
    },
    #[error("supported model {served_model_id} has no checkpoint trial")]
    SupportedModelWithoutCheckpointTrial { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("supported model {served_model_id} has no served trial")]
    SupportedModelWithoutServedTrial { served_model_id: &'static str },
    #[error("the tokenizer file of {served_model_id} cannot be read")]
    TokenizerDocumentNotRead {
        served_model_id: &'static str,
        #[source]
        source: TokenizerDocumentError,
    },
    #[error("the tokenizer of {served_model_id} cannot be opened")]
    TokenizerNotOpened {
        served_model_id: &'static str,
        #[source]
        source: TokenizerError,
    },
    #[error("the checkpoint of {served_model_id} does not hold exactly one tokenizer")]
    TokenizerNotSingleFile {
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
