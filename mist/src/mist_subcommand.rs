#[cfg(feature = "cuda")]
use std::net::SocketAddr;
#[cfg(feature = "cuda")]
use std::path::PathBuf;

use clap::Subcommand;

#[cfg(feature = "cuda")]
use mist_checkpoint_file_paths::checkpoint_location::CheckpointLocation;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_supported_models::supported_models::SupportedModels;

use crate::mist_command_error::MistCommandError;
#[cfg(feature = "cuda")]
use crate::mist_quantize::MistQuantize;
#[cfg(feature = "cuda")]
use crate::mist_serve::MistServe;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum MistSubcommand {
    Fetch {
        served_model_id: String,
    },
    #[cfg(feature = "cuda")]
    Quantize {
        served_model_id: String,
        #[arg(long)]
        checkpoint_directory: PathBuf,
    },
    #[cfg(feature = "cuda")]
    Serve {
        served_model_id: String,
        listen_address: SocketAddr,
        #[arg(long)]
        checkpoint_directory: Option<PathBuf>,
    },
}

impl MistSubcommand {
    /// # Errors
    ///
    /// Returns a [`MistCommandError`] when the model is not supported, its pinned files cannot be downloaded, or it cannot be served or quantized.
    pub fn run(&self) -> Result<(), MistCommandError> {
        match self {
            Self::Fetch { served_model_id } => {
                let supported_models = SupportedModels::default();
                let variant = supported_models
                    .variant(served_model_id)
                    .map_err(|source| MistCommandError::ModelLookup { source })?;

                HuggingFaceDownloader::new()
                    .and_then(|downloader| {
                        variant.checkpoint().pins_to_download().iter().try_for_each(
                            |repository_pin| {
                                downloader.download_into_cache(repository_pin).map(drop)
                            },
                        )
                    })
                    .map_err(|source| MistCommandError::Download { source })
            }
            #[cfg(feature = "cuda")]
            Self::Quantize {
                served_model_id,
                checkpoint_directory,
            } => MistQuantize {
                served_model_id,
                checkpoint_directory,
            }
            .run(),
            #[cfg(feature = "cuda")]
            Self::Serve {
                served_model_id,
                listen_address,
                checkpoint_directory,
            } => MistServe {
                served_model_id,
                listen_address: *listen_address,
                checkpoint_location: checkpoint_directory.clone().map_or(
                    CheckpointLocation::HuggingFaceCache,
                    CheckpointLocation::Directory,
                ),
            }
            .run(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;

    use super::MistSubcommand;
    use crate::mist_command_error::MistCommandError;

    #[cfg(feature = "cuda")]
    fn assert_model_not_quantizable(served_model_id: &'static str) {
        let quantized = MistSubcommand::Quantize {
            served_model_id: served_model_id.to_owned(),
            checkpoint_directory: std::path::PathBuf::from("quantized"),
        }
        .run();

        assert!(
            matches!(
                &quantized,
                Err(MistCommandError::ModelNotQuantizable(model_error))
                    if matches!(
                        model_error.as_ref(),
                        CudaCheckpointQuantizerError::ModelHasNoQuantizedCheckpoint {
                            served_model_id: rejected_model_id
                        } if rejected_model_id == &served_model_id
                    )
            ),
            "{quantized:?}"
        );
    }

    #[test]
    fn fetching_an_unsupported_model_fails() {
        assert!(matches!(
            MistSubcommand::Fetch {
                served_model_id: "unknown".to_owned()
            }
            .run(),
            Err(MistCommandError::ModelLookup { .. })
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantizing_a_generation_model_fails() {
        assert_model_not_quantizable("qwen3.5-0.8b");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantizing_a_published_decision2_model_fails() {
        assert_model_not_quantizable("decision-2.0-eos-0.8b");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantizing_a_published_kev_model_fails() {
        assert_model_not_quantizable("kev-0.8b");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn quantizing_an_unsupported_model_fails() {
        assert!(matches!(
            MistSubcommand::Quantize {
                served_model_id: "unknown".to_owned(),
                checkpoint_directory: std::path::PathBuf::from("quantized"),
            }
            .run(),
            Err(MistCommandError::ModelLookup { .. })
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn serving_an_unsupported_model_fails() {
        assert!(matches!(
            MistSubcommand::Serve {
                served_model_id: "unknown".to_owned(),
                listen_address: std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
                checkpoint_directory: None,
            }
            .run(),
            Err(MistCommandError::ModelLookup { .. })
        ));
    }
}
