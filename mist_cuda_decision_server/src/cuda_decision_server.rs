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
use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_openjev::openjev_decision_codec::OpenJevDecisionCodec;
use mist_decision_openjev::openjev_model_variant::OpenJevModelVariant;
use mist_device_profile::device_profile::DeviceProfile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_lora_adapter::lora_adapted_decoder::LoraAdaptedDecoder;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_server::mist_server::MistServer;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::codec_decision_readout::CodecDecisionReadout;
use crate::codec_decision_server::CodecDecisionServer;
use crate::cuda_decision_server_error::CudaDecisionServerError;
use crate::decision_head::DecisionHead;
use crate::decision_head_readout::DecisionHeadReadout;

pub struct CudaDecisionServer<'model> {
    pub device_profile: &'model dyn DeviceProfile,
    pub checkpoint_file_paths: &'model CheckpointFilePaths,
    pub tokenizer: OpenedTokenizer,
}

impl CudaDecisionServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaDecisionServerError`] of a warm-up token outside the vocabulary, of weights or a joint head that cannot be described, do not validate or cannot be joined, of a codec that cannot be read, or of an engine that cannot be loaded or started.
    pub async fn start_clef(
        self,
        variant: &dyn ClefModelVariant,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        let Self {
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;

        future::ready(Self::full_weights_decision_server(
            variant,
            device_profile,
            checkpoint_file_paths,
            tokenizer,
            |backbone_checkpoint, model_tokenizer| {
                Self::clef_decision_head(
                    variant,
                    checkpoint_file_paths,
                    backbone_checkpoint,
                    model_tokenizer,
                )
            },
        ))
        .and_then(|decision_server| decision_server.start(kernels))
        .await
    }

    /// # Errors
    ///
    /// Returns the [`CudaDecisionServerError`] of a warm-up token outside the vocabulary, of weights that cannot be described or do not validate, of a codec that cannot be read, or of an engine that cannot be loaded or started.
    pub async fn start_decision2(
        self,
        variant: &dyn Decision2ModelVariant,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        let Self {
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;

        future::ready(Self::full_weights_decision_server(
            variant,
            device_profile,
            checkpoint_file_paths,
            tokenizer,
            |_weights_checkpoint, model_tokenizer| {
                Self::decision2_codec(variant, checkpoint_file_paths, model_tokenizer).map(
                    |decision_codec| DecisionHead {
                        decision_codec,
                        readout: DecisionHeadReadout::FinalHiddenStates,
                    },
                )
            },
        ))
        .and_then(|decision_server| decision_server.start(kernels))
        .await
    }

    /// # Errors
    ///
    /// Returns the [`CudaDecisionServerError`] of a warm-up token outside the vocabulary, of a backbone that cannot be laid out, of weights or a low-rank adapter that cannot be described, do not validate or cannot be joined, of a decision head file the checkpoint does not hold exactly once, of a codec that cannot be read, or of an engine that cannot be loaded or started.
    pub async fn start_kev(
        self,
        variant: &dyn KevModelVariant,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        let Self {
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;

        match variant.backbone() {
            KevBackbone::FullWeights => {
                future::ready(Self::full_weights_decision_server(
                    variant,
                    device_profile,
                    checkpoint_file_paths,
                    tokenizer,
                    |_weights_checkpoint, model_tokenizer| {
                        Self::kev_codec(variant, checkpoint_file_paths, model_tokenizer).map(
                            |decision_codec| DecisionHead {
                                decision_codec,
                                readout: DecisionHeadReadout::FinalHiddenStates,
                            },
                        )
                    },
                ))
                .and_then(|decision_server| decision_server.start(kernels))
                .await
            }
            KevBackbone::LoraAdapted {
                base_architecture,
                lora_layout,
            } => {
                Box::pin(Self::start_lora_adapted_kev(
                    variant,
                    base_architecture,
                    lora_layout,
                    device_profile,
                    checkpoint_file_paths,
                    tokenizer,
                    kernels,
                ))
                .await
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaDecisionServerError`] of a warm-up token outside the vocabulary, of weights that cannot be described or do not validate, of an option label the tokenizer does not encode as one token of its own, or of an engine that cannot be loaded or started.
    pub async fn start_openjev(
        self,
        variant: &dyn OpenJevModelVariant,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        let Self {
            device_profile,
            checkpoint_file_paths,
            tokenizer,
        } = self;

        future::ready(Self::full_weights_decision_server(
            variant,
            device_profile,
            checkpoint_file_paths,
            tokenizer,
            |_weights_checkpoint, model_tokenizer| {
                OpenJevDecisionCodec::new(model_tokenizer, variant.calibration())
                    .map(|decision_codec| DecisionHead {
                        decision_codec,
                        readout: DecisionHeadReadout::LastTokenLogits,
                    })
                    .map_err(CudaDecisionServerError::OpenJevCodecNotBuilt)
            },
        ))
        .and_then(|decision_server| decision_server.start(kernels))
        .await
    }

    fn clef_decision_head(
        variant: &dyn ClefModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        backbone_checkpoint: &ValidatedSafetensorsCheckpoint,
        model_tokenizer: ModelTokenizer,
    ) -> Result<DecisionHead<ClefDecisionCodec>, CudaDecisionServerError> {
        variant
            .head_layout()
            .checked_tensor_schemas()
            .ok_or(CudaDecisionServerError::ClefHeadSchemasNotDerivable)
            .and_then(|head_tensor_schemas| {
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    &head_tensor_schemas,
                    &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
                )
                .map_err(CudaDecisionServerError::ClefHeadCheckpointNotValidated)
            })
            .and_then(|head_checkpoint| {
                variant
                    .head_layout()
                    .readout_program()
                    .map_err(CudaDecisionServerError::ClefReadoutProgramNotValid)
                    .and_then(|readout_program| {
                        ClefDecisionCodec::read(
                            variant,
                            backbone_checkpoint,
                            &head_checkpoint,
                            &readout_program,
                            model_tokenizer,
                        )
                        .map_err(CudaDecisionServerError::ClefCodecNotReadable)
                        .map(|decision_codec| DecisionHead {
                            decision_codec,
                            readout: DecisionHeadReadout::Program {
                                readout_program,
                                head_checkpoint,
                            },
                        })
                    })
            })
    }

    fn decision2_codec(
        variant: &dyn Decision2ModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        model_tokenizer: ModelTokenizer,
    ) -> Result<Decision2DecisionCodec, CudaDecisionServerError> {
        Decision2DecisionCodec::read(
            variant,
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::ScoreBias),
            model_tokenizer,
        )
        .map_err(CudaDecisionServerError::Decision2CodecNotReadable)
    }

    fn full_weights_decision_server<'model, TDecisionCodec>(
        variant: &'model dyn ModelVariant,
        device_profile: &'model dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        OpenedTokenizer {
            tokenizer_json,
            model_tokenizer,
        }: OpenedTokenizer,
        decision_head_of: impl FnOnce(
            &ValidatedSafetensorsCheckpoint,
            ModelTokenizer,
        )
            -> Result<DecisionHead<TDecisionCodec>, CudaDecisionServerError>,
    ) -> Result<CodecDecisionServer<'model, TDecisionCodec>, CudaDecisionServerError> {
        model_tokenizer
            .token_id(variant.warmup_token_text())
            .map_err(CudaDecisionServerError::WarmupTokenNotInVocabulary)
            .and_then(|warmup_token_id| {
                variant
                    .architecture()
                    .checked_decoder_layout_and_tensor_schemas()
                    .ok_or(CudaDecisionServerError::DecoderLayoutAndTensorSchemasNotDerivable)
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
                            .map_err(CudaDecisionServerError::WeightsCheckpointNotValidated)
                            .and_then(|weights_checkpoint| {
                                decision_head_of(&weights_checkpoint, model_tokenizer).and_then(
                                    |DecisionHead {
                                         decision_codec,
                                         readout,
                                     }| {
                                        let decision_server =
                                            |checkpoint, readout| CodecDecisionServer {
                                                variant,
                                                device_profile,
                                                model_weights: CudaModelWeights {
                                                    decoder_layout,
                                                    checkpoint,
                                                },
                                                tokenizer_json,
                                                decision_codec,
                                                readout,
                                                warmup_token_id,
                                            };

                                        match readout {
                                            DecisionHeadReadout::FinalHiddenStates => {
                                                Ok(decision_server(
                                                    weights_checkpoint,
                                                    CodecDecisionReadout::HiddenStates(
                                                        CudaHiddenStateReadout::FinalHiddenStates,
                                                    ),
                                                ))
                                            }
                                            DecisionHeadReadout::LastTokenLogits => Ok(decision_server(
                                                weights_checkpoint,
                                                CodecDecisionReadout::LastTokenLogits,
                                            )),
                                            DecisionHeadReadout::Program {
                                                readout_program,
                                                head_checkpoint,
                                            } => weights_checkpoint
                                                .joined(head_checkpoint)
                                                .map_err(
                                                    CudaDecisionServerError::DecisionHeadNotJoinedToBackbone,
                                                )
                                                .map(|checkpoint| {
                                                    decision_server(
                                                        checkpoint,
                                                        CodecDecisionReadout::HiddenStates(
                                                            CudaHiddenStateReadout::Program(
                                                                readout_program,
                                                            ),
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

    fn kev_codec(
        variant: &dyn KevModelVariant,
        checkpoint_file_paths: &CheckpointFilePaths,
        model_tokenizer: ModelTokenizer,
    ) -> Result<KevDecisionCodec, CudaDecisionServerError> {
        checkpoint_file_paths
            .single_path_for_role(CheckpointFileRole::DecisionHead)
            .map_err(CudaDecisionServerError::KevDecisionHeadNotLocated)
            .and_then(|head_path| {
                KevDecisionCodec::read(variant, &head_path, model_tokenizer)
                    .map_err(CudaDecisionServerError::KevCodecNotReadable)
            })
    }

    fn lora_adapted_kev_decision_server<'model>(
        variant: &'model dyn KevModelVariant,
        backbone_tensor_schemas: &ConsumedAndIgnoredTensorSchemas,
        device_profile: &'model dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        OpenedTokenizer {
            tokenizer_json,
            model_tokenizer,
        }: OpenedTokenizer,
        lora_adapted_decoder: &'model LoraAdaptedDecoder<'model>,
    ) -> Result<CodecDecisionServer<'model, KevDecisionCodec>, CudaDecisionServerError> {
        model_tokenizer
            .token_id(variant.warmup_token_text())
            .map_err(CudaDecisionServerError::WarmupTokenNotInVocabulary)
            .and_then(|warmup_token_id| {
                Self::kev_codec(variant, checkpoint_file_paths, model_tokenizer).and_then(
                    |decision_codec| {
                        Self::lora_adapted_kev_model_weights(
                            backbone_tensor_schemas,
                            checkpoint_file_paths,
                            lora_adapted_decoder,
                        )
                        .map(|model_weights| CodecDecisionServer {
                            variant,
                            device_profile,
                            model_weights,
                            tokenizer_json,
                            decision_codec,
                            readout: CodecDecisionReadout::HiddenStates(
                                CudaHiddenStateReadout::FinalHiddenStates,
                            ),
                            warmup_token_id,
                        })
                    },
                )
            })
    }

    fn lora_adapted_kev_model_weights(
        backbone_tensor_schemas: &ConsumedAndIgnoredTensorSchemas,
        checkpoint_file_paths: &CheckpointFilePaths,
        lora_adapted_decoder: &LoraAdaptedDecoder<'_>,
    ) -> Result<CudaModelWeights, CudaDecisionServerError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            backbone_tensor_schemas,
            &checkpoint_file_paths.paths_for_role(CheckpointFileRole::WeightsShard),
        )
        .map_err(CudaDecisionServerError::LoraBackboneCheckpointNotValidated)
        .and_then(|backbone_checkpoint| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                &lora_adapted_decoder.adapter_tensor_schemas(),
                &checkpoint_file_paths.paths_for_role(CheckpointFileRole::LoraAdapterShard),
            )
            .map_err(CudaDecisionServerError::LoraAdapterCheckpointNotValidated)
            .and_then(|adapter_checkpoint| {
                backbone_checkpoint
                    .joined(adapter_checkpoint)
                    .map_err(CudaDecisionServerError::LoraAdapterNotJoinedToBackbone)
            })
            .map(|checkpoint| CudaModelWeights {
                decoder_layout: lora_adapted_decoder.adapted_decoder_layout.clone(),
                checkpoint,
            })
        })
    }

    async fn start_lora_adapted_kev(
        variant: &dyn KevModelVariant,
        base_architecture: &Qwen3_5Architecture,
        lora_layout: &LoraAdapterLayout,
        device_profile: &dyn DeviceProfile,
        checkpoint_file_paths: &CheckpointFilePaths,
        tokenizer: OpenedTokenizer,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaDecisionServerError> {
        future::ready(
            KevBackboneLayoutAndSchemas::new(base_architecture, lora_layout)
                .map_err(CudaDecisionServerError::KevBackboneNotLaidOut),
        )
        .and_then(
            |KevBackboneLayoutAndSchemas {
                 adapted_decoder_layout,
                 backbone_tensor_schemas,
             }| async move {
                let lora_adapted_decoder = LoraAdaptedDecoder {
                    lora_adapter_layout: lora_layout,
                    adapted_decoder_layout: &adapted_decoder_layout,
                };

                future::ready(Self::lora_adapted_kev_decision_server(
                    variant,
                    &backbone_tensor_schemas,
                    device_profile,
                    checkpoint_file_paths,
                    tokenizer,
                    &lora_adapted_decoder,
                ))
                .and_then(|decision_server| decision_server.start(kernels))
                .await
            },
        )
        .await
    }
}
