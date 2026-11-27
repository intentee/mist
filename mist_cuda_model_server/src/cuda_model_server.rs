use std::path::PathBuf;

use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_kev::kev_backbone_layout::KevBackboneLayout;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_device_profile::device_profile::DeviceProfile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_lora_adapter::lora_adapter_tensor_schemas::LoraAdapterTensorSchemas;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_server::mist_server::MistServer;
use mist_supported_models::supported_model::SupportedModel;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::cuda_decision_server::CudaDecisionServer;
use crate::cuda_generation_server::CudaGenerationServer;
use crate::cuda_model_server_error::CudaModelServerError;
use crate::decision_head::DecisionHead;
use crate::decision_head_readout::DecisionHeadReadout;
use crate::engine_checkpoint_files::EngineCheckpointFiles;
use crate::opened_tokenizer::OpenedTokenizer;

pub struct CudaModelServer<'model> {
    pub supported_model: &'model SupportedModel,
    pub device_profile: &'model dyn DeviceProfile,
    pub checkpoint_file_paths: CheckpointFilePaths,
}

impl CudaModelServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaModelServerError`] of checkpoint files that do not hold one tokenizer, of a decision codec, tokenizer, capacity plan, backend or engine that cannot be set up, or of an engine that does not become ready.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError> {
        let Self {
            supported_model,
            device_profile,
            checkpoint_file_paths,
        } = self;

        match supported_model {
            SupportedModel::Clef(variant) => {
                future::ready(Self::base_decision_server(
                    variant.as_ref(),
                    device_profile,
                    &checkpoint_file_paths,
                    |backbone_checkpoint, model_tokenizer| {
                        Self::clef_decision_head(
                            variant.as_ref(),
                            &checkpoint_file_paths,
                            backbone_checkpoint,
                            model_tokenizer,
                        )
                    },
                ))
                .and_then(|decision_server| decision_server.start(kernels))
                .await
            }
            SupportedModel::Decision2(variant) => {
                future::ready(Self::base_decision_server(
                    variant.as_ref(),
                    device_profile,
                    &checkpoint_file_paths,
                    |_weights_checkpoint, model_tokenizer| {
                        Self::decision2_codec(
                            variant.as_ref(),
                            &checkpoint_file_paths,
                            model_tokenizer,
                        )
                        .map(|decision_codec| DecisionHead {
                            decision_codec,
                            readout: DecisionHeadReadout::FinalHiddenStates,
                        })
                    },
                ))
                .and_then(|decision_server| decision_server.start(kernels))
                .await
            }
            SupportedModel::Generation(variant) => {
                future::ready(
                    EngineCheckpointFiles::of_checkpoint_file_paths(&checkpoint_file_paths).map(
                        |checkpoint_files| CudaGenerationServer {
                            variant: variant.as_ref(),
                            device_profile,
                            checkpoint_files,
                        },
                    ),
                )
                .and_then(|generation_server| generation_server.start(kernels))
                .await
            }
            SupportedModel::Kev(variant) => {
                future::ready(
                    KevBackboneLayout::new(variant.backbone_architecture(), variant.lora_layout())
                        .map_err(CudaModelServerError::KevBackboneNotLaidOut),
                )
                .and_then(
                    |KevBackboneLayout {
                         adapted_decoder_layout,
                     }| async move {
                        let lora_adapter_tensor_schemas = LoraAdapterTensorSchemas {
                            lora_adapter_layout: variant.lora_layout(),
                            adapted_decoder_layout: &adapted_decoder_layout,
                        };

                        future::ready(Self::kev_decision_server(
                            variant.as_ref(),
                            device_profile,
                            &checkpoint_file_paths,
                            &lora_adapter_tensor_schemas,
                        ))
                        .and_then(|decision_server| decision_server.start(kernels))
                        .await
                    },
                )
                .await
            }
        }
    }

    fn base_decision_server<'variant, TDecisionCodec>(
        variant: &'variant dyn ModelVariant,
        device_profile: &'variant dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        decision_head_of: impl FnOnce(
            &ValidatedSafetensorsCheckpoint,
            ModelTokenizer,
        )
            -> Result<DecisionHead<TDecisionCodec>, CudaModelServerError>,
    ) -> Result<CudaDecisionServer<'variant, TDecisionCodec>, CudaModelServerError> {
        EngineCheckpointFiles::of_checkpoint_file_paths(checkpoint_file_paths).and_then(
            |EngineCheckpointFiles {
                 weight_shard_paths,
                 tokenizer_path,
             }| {
                OpenedTokenizer::open(&tokenizer_path).and_then(
                    |OpenedTokenizer {
                         tokenizer_json,
                         model_tokenizer,
                     }| {
                        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                            variant.architecture(),
                            &weight_shard_paths,
                        )
                        .map_err(CudaModelServerError::WeightsCheckpointNotValidated)
                        .and_then(|weights_checkpoint| {
                            decision_head_of(&weights_checkpoint, model_tokenizer).and_then(
                                |DecisionHead {
                                     decision_codec,
                                     readout,
                                 }| {
                                    CudaModelWeights::of_architecture(
                                        variant.architecture(),
                                        weights_checkpoint,
                                    )
                                    .map_err(CudaModelServerError::ModelWeightsNotDescribable)
                                    .map(
                                        |mut model_weights| {
                                            let hidden_state_readout = match readout {
                                                DecisionHeadReadout::FinalHiddenStates => {
                                                    CudaHiddenStateReadout::FinalHiddenStates
                                                }
                                                DecisionHeadReadout::Program {
                                                    readout_program,
                                                    head_checkpoint,
                                                } => {
                                                    model_weights.checkpoints.push(head_checkpoint);

                                                    CudaHiddenStateReadout::Program(readout_program)
                                                }
                                            };

                                            CudaDecisionServer {
                                                variant,
                                                device_profile,
                                                model_weights,
                                                tokenizer_json,
                                                decision_codec,
                                                hidden_state_readout,
                                            }
                                        },
                                    )
                                },
                            )
                        })
                    },
                )
            },
        )
    }

    fn clef_decision_head(
        variant: &dyn ClefModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        backbone_checkpoint: &ValidatedSafetensorsCheckpoint,
        model_tokenizer: ModelTokenizer,
    ) -> Result<DecisionHead<ClefDecisionCodec>, CudaModelServerError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            variant.head_layout(),
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
        )
        .map_err(CudaModelServerError::ClefHeadCheckpointNotValidated)
        .and_then(|head_checkpoint| {
            variant
                .head_layout()
                .readout_program()
                .and_then(|readout_program| {
                    ClefDecisionCodec::read(
                        variant,
                        backbone_checkpoint,
                        &head_checkpoint,
                        &readout_program,
                        model_tokenizer,
                    )
                    .map(|decision_codec| DecisionHead {
                        decision_codec,
                        readout: DecisionHeadReadout::Program {
                            readout_program,
                            head_checkpoint,
                        },
                    })
                })
                .map_err(CudaModelServerError::ClefCodecNotReadable)
        })
    }

    fn decision2_codec(
        variant: &dyn Decision2ModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        model_tokenizer: ModelTokenizer,
    ) -> Result<Decision2DecisionCodec, CudaModelServerError> {
        Decision2DecisionCodec::read(
            variant,
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::ScoreBias),
            model_tokenizer,
        )
        .map_err(CudaModelServerError::Decision2CodecNotReadable)
    }

    fn kev_decision_server<'variant>(
        variant: &'variant dyn KevModelVariant,
        device_profile: &'variant dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        lora_adapter_tensor_schemas: &'variant LoraAdapterTensorSchemas<'variant>,
    ) -> Result<CudaDecisionServer<'variant, KevDecisionCodec>, CudaModelServerError> {
        EngineCheckpointFiles::of_checkpoint_file_paths(checkpoint_file_paths).and_then(
            |EngineCheckpointFiles {
                 weight_shard_paths,
                 tokenizer_path,
             }| {
                OpenedTokenizer::open(&tokenizer_path).and_then(
                    |OpenedTokenizer {
                         tokenizer_json,
                         model_tokenizer,
                     }| {
                        checkpoint_file_paths
                            .single_path_for_role(CheckpointFileRole::DecisionHead)
                            .map_err(CudaModelServerError::CheckpointRoleNotExactlyOneFile)
                            .and_then(|head_path| {
                                KevDecisionCodec::read(variant, &head_path, model_tokenizer)
                                    .map_err(CudaModelServerError::KevCodecNotReadable)
                            })
                            .and_then(|decision_codec| {
                                Self::kev_model_weights(
                                    variant,
                                    checkpoint_file_paths,
                                    &weight_shard_paths,
                                    lora_adapter_tensor_schemas,
                                )
                                .map(|model_weights| {
                                    CudaDecisionServer {
                                        variant,
                                        device_profile,
                                        model_weights,
                                        tokenizer_json,
                                        decision_codec,
                                        hidden_state_readout:
                                            CudaHiddenStateReadout::FinalHiddenStates,
                                    }
                                })
                            })
                    },
                )
            },
        )
    }

    fn kev_model_weights(
        variant: &dyn KevModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        weight_shard_paths: &[PathBuf],
        lora_adapter_tensor_schemas: &LoraAdapterTensorSchemas<'_>,
    ) -> Result<CudaModelWeights, CudaModelServerError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            variant.backbone_architecture(),
            weight_shard_paths,
        )
        .map_err(CudaModelServerError::WeightsCheckpointNotValidated)
        .and_then(|backbone_checkpoint| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                lora_adapter_tensor_schemas,
                &checkpoint_file_paths.paths_for_role(CheckpointFileRole::LoraAdapterShard),
            )
            .map_err(CudaModelServerError::LoraAdapterCheckpointNotValidated)
            .map(|adapter_checkpoint| CudaModelWeights {
                decoder_layout: lora_adapter_tensor_schemas.adapted_decoder_layout.clone(),
                checkpoints: vec![backbone_checkpoint, adapter_checkpoint],
            })
        })
    }
}
