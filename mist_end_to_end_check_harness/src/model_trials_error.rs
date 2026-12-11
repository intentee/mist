use std::io;
use std::time::Duration;

use thiserror::Error;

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
    #[error("supported model {served_model_id} has no checkpoint trial")]
    SupportedModelWithoutCheckpointTrial { served_model_id: &'static str },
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
