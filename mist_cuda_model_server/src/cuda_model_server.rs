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
use mist_decision_kev::kev_backbone::KevBackbone;
use mist_decision_kev::kev_backbone_layout::KevBackboneLayout;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_device_profile::device_profile::DeviceProfile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_lora_adapter::lora_adapter_tensor_schemas::LoraAdapterTensorSchemas;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_server::mist_server::MistServer;
use mist_supported_models::supported_model::SupportedModel;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::cuda_decision_server::CudaDecisionServer;
use crate::cuda_generation_server::CudaGenerationServer;
use crate::cuda_model_server_error::CudaModelServerError;
use crate::decision_head::DecisionHead;
use crate::decision_head_readout::DecisionHeadReadout;
use crate::started_cuda_model_server::StartedCudaModelServer;

pub struct CudaModelServer<'model> {
    pub supported_model: &'model SupportedModel,
    pub device_profile: &'model dyn DeviceProfile,
    pub checkpoint_file_paths: CheckpointFilePaths,
    pub tokenizer: OpenedTokenizer,
}

impl CudaModelServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaModelServerError`] of a weights, Clef head or low-rank adapter checkpoint that does not validate, of model weights that cannot be described or joined to their decision head or adapter, of a decision head file the checkpoint does not hold exactly once, of a decision codec or Kev backbone that cannot be read or laid out, of an end-of-generation, chat marker or warm-up token outside the vocabulary, of a token byte table, grammar compiler or JSON-object output format that cannot be built, of embedding rows past usize, of a step capacity, cache capacity, backend or engine that cannot be derived, planned, reserved, loaded, built or started, or of an engine that stops while it warms up.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<StartedCudaModelServer, CudaModelServerError> {
        let Self {
            supported_model,
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;

        let mist_server = match supported_model {
            SupportedModel::Clef(variant) => {
                future::ready(Self::base_decision_server(
                    variant.as_ref(),
                    device_profile,
                    &checkpoint_file_paths,
                    tokenizer,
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
                    tokenizer,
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
                CudaGenerationServer {
                    variant: variant.as_ref(),
                    device_profile,
                    weight_shard_paths: checkpoint_file_paths
                        .paths_for_role(CheckpointFileRole::WeightsShard),
                    tokenizer,
                }
                .start(kernels)
                .await
            }
            SupportedModel::Kev(variant) => match variant.backbone() {
                KevBackbone::FullWeights => {
                    future::ready(Self::base_decision_server(
                        variant.as_ref(),
                        device_profile,
                        &checkpoint_file_paths,
                        tokenizer,
                        |_weights_checkpoint, model_tokenizer| {
                            Self::kev_codec(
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
                KevBackbone::LoraAdapted {
                    base_architecture,
                    lora_layout,
                } => {
                    Self::lora_adapted_kev_server(
                        variant.as_ref(),
                        base_architecture,
                        lora_layout,
                        device_profile,
                        &checkpoint_file_paths,
                        tokenizer,
                        kernels,
                    )
                    .await
                }
            },
        };

        mist_server.map(StartedCudaModelServer::new)
    }

    fn base_decision_server<'variant, TDecisionCodec>(
        variant: &'variant dyn ModelVariant,
        device_profile: &'variant dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        OpenedTokenizer {
            tokenizer_json,
            model_tokenizer,
        }: OpenedTokenizer,
        decision_head_of: impl FnOnce(
            &ValidatedSafetensorsCheckpoint,
            ModelTokenizer,
        )
            -> Result<DecisionHead<TDecisionCodec>, CudaModelServerError>,
    ) -> Result<CudaDecisionServer<'variant, TDecisionCodec>, CudaModelServerError> {
        model_tokenizer
            .token_id(variant.warmup_token_text())
            .map_err(CudaModelServerError::WarmupTokenNotInVocabulary)
            .and_then(|warmup_token_id| {
                variant
                    .architecture()
                    .checked_decoder_layout_and_tensor_schemas()
                    .ok_or(CudaModelServerError::ModelLayoutAndSchemasNotDerivable)
                    .and_then(
                        |DecoderLayoutAndTensorSchemas {
                             decoder_layout,
                             tensor_schemas,
                         }| {
                            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                                &tensor_schemas,
                                &checkpoint_file_paths
                                    .paths_for_role(CheckpointFileRole::WeightsShard),
                            )
                            .map_err(CudaModelServerError::WeightsCheckpointNotValidated)
                            .and_then(|weights_checkpoint| {
                                decision_head_of(&weights_checkpoint, model_tokenizer).and_then(
                                    |DecisionHead {
                                         decision_codec,
                                         readout,
                                     }| {
                                        let decision_server =
                                            |checkpoint, hidden_state_readout| CudaDecisionServer {
                                                variant,
                                                device_profile,
                                                model_weights: CudaModelWeights {
                                                    decoder_layout,
                                                    checkpoint,
                                                },
                                                tokenizer_json,
                                                decision_codec,
                                                hidden_state_readout,
                                                warmup_token_id,
                                            };

                                        match readout {
                                            DecisionHeadReadout::FinalHiddenStates => {
                                                Ok(decision_server(
                                                    weights_checkpoint,
                                                    CudaHiddenStateReadout::FinalHiddenStates,
                                                ))
                                            }
                                            DecisionHeadReadout::Program {
                                                readout_program,
                                                head_checkpoint,
                                            } => weights_checkpoint
                                                .joined(head_checkpoint)
                                                .map_err(
                                                    CudaModelServerError::DecisionHeadNotJoinedToBackbone,
                                                )
                                                .map(|checkpoint| {
                                                    decision_server(
                                                        checkpoint,
                                                        CudaHiddenStateReadout::Program(
                                                            readout_program,
                                                        ),
                                                    )
                                                }),
                                        }
                                    },
                                )
                            })
                        },
                    )
            })
    }

    fn clef_decision_head(
        variant: &dyn ClefModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        backbone_checkpoint: &ValidatedSafetensorsCheckpoint,
        model_tokenizer: ModelTokenizer,
    ) -> Result<DecisionHead<ClefDecisionCodec>, CudaModelServerError> {
        variant
            .head_layout()
            .checked_tensor_schemas()
            .ok_or(CudaModelServerError::ClefHeadSchemasNotDerivable)
            .and_then(|head_tensor_schemas| {
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    &head_tensor_schemas,
                    &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
                )
                .map_err(CudaModelServerError::ClefHeadCheckpointNotValidated)
            })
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

    fn kev_codec(
        variant: &dyn KevModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        model_tokenizer: ModelTokenizer,
    ) -> Result<KevDecisionCodec, CudaModelServerError> {
        checkpoint_file_paths
            .single_path_for_role(CheckpointFileRole::DecisionHead)
            .map_err(CudaModelServerError::CheckpointRoleNotExactlyOneFile)
            .and_then(|head_path| {
                KevDecisionCodec::read(variant, &head_path, model_tokenizer)
                    .map_err(CudaModelServerError::KevCodecNotReadable)
            })
    }

    fn lora_adapted_kev_decision_server<'variant>(
        variant: &'variant dyn KevModelVariant,
        backbone_tensor_schemas: &ConsumedAndIgnoredTensorSchemas,
        device_profile: &'variant dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        OpenedTokenizer {
            tokenizer_json,
            model_tokenizer,
        }: OpenedTokenizer,
        lora_adapter_tensor_schemas: &'variant LoraAdapterTensorSchemas<'variant>,
    ) -> Result<CudaDecisionServer<'variant, KevDecisionCodec>, CudaModelServerError> {
        model_tokenizer
            .token_id(variant.warmup_token_text())
            .map_err(CudaModelServerError::WarmupTokenNotInVocabulary)
            .and_then(|warmup_token_id| {
                Self::kev_codec(variant, checkpoint_file_paths, model_tokenizer).and_then(
                    |decision_codec| {
                        Self::lora_adapted_kev_model_weights(
                            backbone_tensor_schemas,
                            checkpoint_file_paths,
                            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::WeightsShard),
                            lora_adapter_tensor_schemas,
                        )
                        .map(|model_weights| CudaDecisionServer {
                            variant,
                            device_profile,
                            model_weights,
                            tokenizer_json,
                            decision_codec,
                            hidden_state_readout: CudaHiddenStateReadout::FinalHiddenStates,
                            warmup_token_id,
                        })
                    },
                )
            })
    }

    fn lora_adapted_kev_model_weights(
        backbone_tensor_schemas: &ConsumedAndIgnoredTensorSchemas,
        checkpoint_file_paths: &CheckpointFilePaths,
        weight_shard_paths: &[PathBuf],
        lora_adapter_tensor_schemas: &LoraAdapterTensorSchemas<'_>,
    ) -> Result<CudaModelWeights, CudaModelServerError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            backbone_tensor_schemas,
            weight_shard_paths,
        )
        .map_err(CudaModelServerError::WeightsCheckpointNotValidated)
        .and_then(|backbone_checkpoint| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                &lora_adapter_tensor_schemas.tensor_schemas(),
                &checkpoint_file_paths.paths_for_role(CheckpointFileRole::LoraAdapterShard),
            )
            .map_err(CudaModelServerError::LoraAdapterCheckpointNotValidated)
            .and_then(|adapter_checkpoint| {
                backbone_checkpoint
                    .joined(adapter_checkpoint)
                    .map_err(CudaModelServerError::LoraAdapterNotJoinedToBackbone)
            })
            .map(|checkpoint| CudaModelWeights {
                decoder_layout: lora_adapter_tensor_schemas.adapted_decoder_layout.clone(),
                checkpoint,
            })
        })
    }

    async fn lora_adapted_kev_server(
        variant: &dyn KevModelVariant,
        base_architecture: &Qwen3_5Architecture,
        lora_layout: &LoraAdapterLayout,
        device_profile: &dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        tokenizer: OpenedTokenizer,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaModelServerError> {
        future::ready(
            KevBackboneLayout::new(base_architecture, lora_layout)
                .map_err(CudaModelServerError::KevBackboneNotLaidOut),
        )
        .and_then(
            |KevBackboneLayout {
                 adapted_decoder_layout,
                 backbone_tensor_schemas,
             }| async move {
                let lora_adapter_tensor_schemas = LoraAdapterTensorSchemas {
                    lora_adapter_layout: lora_layout,
                    adapted_decoder_layout: &adapted_decoder_layout,
                };

                future::ready(Self::lora_adapted_kev_decision_server(
                    variant,
                    &backbone_tensor_schemas,
                    device_profile,
                    checkpoint_file_paths,
                    tokenizer,
                    &lora_adapter_tensor_schemas,
                ))
                .and_then(|decision_server| decision_server.start(kernels))
                .await
            },
        )
        .await
    }
}
