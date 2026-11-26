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
    use mist_model_variant::model_variant::ModelVariant;
    use mist_model_variant_clef_flash::clef_flash::ClefFlash;
    use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
    use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
    use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
    use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

    use super::MistSubcommand;
    use crate::mist_command_error::MistCommandError;

    #[test]
    fn fetching_a_supported_model_fills_the_hugging_face_cache() {
        MistSubcommand::Fetch {
            served_model_id: Qwen3_5_0_8b::default().served_model_id().to_owned(),
        }
        .run()
        .unwrap();
    }

    #[test]
    fn fetching_kev_retrieves_the_files_of_both_pinned_repositories() {
        MistSubcommand::Fetch {
            served_model_id: Kev0_8b::default().served_model_id.to_owned(),
        }
        .run()
        .unwrap();
    }

    #[test]
    fn fetching_clef_flash_retrieves_every_weight_shard_of_its_pin() {
        MistSubcommand::Fetch {
            served_model_id: ClefFlash::default().served_model_id.to_owned(),
        }
        .run()
        .unwrap();
    }

    #[test]
    fn fetching_decision2_eos_retrieves_files_nested_in_repository_directories() {
        MistSubcommand::Fetch {
            served_model_id: Decision2Eos0_8b::default().served_model_id.to_owned(),
        }
        .run()
        .unwrap();
    }

    #[test]
    fn fetching_decision2_kai_retrieves_its_score_bias() {
        MistSubcommand::Fetch {
            served_model_id: Decision2Kai0_6b::default().served_model_id.to_owned(),
        }
        .run()
        .unwrap();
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
}
