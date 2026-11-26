#[cfg(feature = "cuda")]
use std::net::SocketAddr;

use clap::Subcommand;

use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_supported_models::supported_models::SupportedModels;

use crate::mist_command_error::MistCommandError;
#[cfg(feature = "cuda")]
use crate::mist_serve::MistServe;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum MistSubcommand {
    Fetch {
        served_model_id: String,
    },
    #[cfg(feature = "cuda")]
    Serve {
        served_model_id: String,
        listen_address: SocketAddr,
    },
}

impl MistSubcommand {
    /// # Errors
    ///
    /// Returns a [`MistCommandError`] when the model is not supported or its pinned files cannot be downloaded.
    pub fn run(&self) -> Result<(), MistCommandError> {
        match self {
            Self::Fetch { served_model_id } => {
                let supported_models = SupportedModels::default();
                let variant = supported_models
                    .variant(served_model_id)
                    .map_err(|source| MistCommandError::ModelLookup { source })?;

                let downloader = HuggingFaceDownloader::default();

                variant
                    .checkpoint_pins()
                    .iter()
                    .try_for_each(|checkpoint_pin| {
                        downloader.download_into_cache(checkpoint_pin).map(drop)
                    })
                    .map_err(|source| MistCommandError::Download { source })
            }
            #[cfg(feature = "cuda")]
            Self::Serve {
                served_model_id,
                listen_address,
            } => MistServe {
                served_model_id,
                listen_address: *listen_address,
            }
            .run(),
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
            Err(MistCommandError::ModelLookup { .. })
        ));
    }
}
