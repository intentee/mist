#[cfg(feature = "cuda")]
use std::net::SocketAddr;
#[cfg(feature = "cuda")]
use std::num::NonZeroU32;

use clap::Subcommand;

use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;

use crate::mist_command_error::MistCommandError;
#[cfg(feature = "cuda")]
use crate::serve_qwen4::serve_qwen4;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum MistSubcommand {
    Fetch {
        served_model_id: String,
    },
    #[cfg(feature = "cuda")]
    Serve {
        served_model_id: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: SocketAddr,
        #[arg(long)]
        max_active_slots: Option<NonZeroU32>,
    },
}

impl MistSubcommand {
    /// # Errors
    ///
    /// Returns a [`MistCommandError`] when the model is unsupported or cannot be fetched or served.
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
                    .map_err(MistCommandError::Download)
            }
            #[cfg(feature = "cuda")]
            Self::Serve {
                served_model_id,
                listen,
                max_active_slots,
            } => {
                if served_model_id != SERVED_MODEL_ID {
                    return Err(MistCommandError::UnsupportedModel {
                        served_model_id: served_model_id.clone(),
                        expected_model_id: SERVED_MODEL_ID,
                    });
                }

                serve_qwen4(*listen, *max_active_slots)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use std::net::Ipv4Addr;
    #[cfg(feature = "cuda")]
    use std::net::SocketAddr;
    #[cfg(feature = "cuda")]
    use std::num::NonZeroU32;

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

    #[cfg(feature = "cuda")]
    #[test]
    fn serving_an_unsupported_model_fails() {
        assert!(matches!(
            MistSubcommand::Serve {
                served_model_id: "unknown".to_owned(),
                listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
                max_active_slots: NonZeroU32::new(16),
            }
            .run(),
            Err(MistCommandError::UnsupportedModel { .. })
        ));
    }
}
