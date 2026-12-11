use clap::Subcommand;

use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;

use crate::mist_command_error::MistCommandError;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum MistSubcommand {
    Fetch { served_model_id: String },
}

impl MistSubcommand {
    /// # Errors
    ///
    /// Returns a [`MistCommandError`] when the model is unsupported or its pinned files cannot be downloaded.
    pub fn run(&self) -> Result<(), MistCommandError> {
        match self {
            Self::Fetch { served_model_id } => {
                if served_model_id != SERVED_MODEL_ID {
                    return Err(MistCommandError::UnsupportedModel {
                        served_model_id: served_model_id.clone(),
                        expected_model_id: SERVED_MODEL_ID,
                    });
                }

                HuggingFaceDownloader::new()
                    .and_then(|downloader| {
                        downloader
                            .download_into_cache(&qwen4_nvfp4_repository_pin())
                            .map(drop)
                    })
                    .map_err(|source| MistCommandError::Download { source })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MistSubcommand;
    use crate::mist_command_error::MistCommandError;

    #[test]
    fn fetching_an_unsupported_model_fails() {
        assert!(matches!(
            MistSubcommand::Fetch {
                served_model_id: "unknown".to_owned()
            }
            .run(),
            Err(MistCommandError::UnsupportedModel { .. })
        ));
    }
}
