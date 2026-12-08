use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_chat_output::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_cuda_loaded_engine::ready_cuda_engine::ReadyCudaEngine;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_http_native_generation::native_generation_api::NativeGenerationApi;
use mist_http_openai::openai_api::OpenAiApi;
use mist_inference_engine::generation_request::GenerationRequest;
use mist_inference_engine::log_probability_request::LogProbabilityRequest;
use mist_inference_engine::output_constraint::OutputConstraint;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_variant::end_of_generation_token_texts::EndOfGenerationTokenTexts;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_token_constraint_compiler_with_json_object_format::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_server::mist_server::MistServer;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::cuda_generation_server_error::CudaGenerationServerError;
use crate::generation_vocabulary::GenerationVocabulary;

use crate::prepared_generation_server::PreparedGenerationServer;

pub struct CudaGenerationServer<'variant> {
    pub variant: &'variant dyn GenerationModelVariant,
    pub device_profile: &'variant dyn DeviceProfile,
    pub weight_shard_paths: Vec<PathBuf>,
    pub tokenizer: OpenedTokenizer,
}

impl CudaGenerationServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaGenerationServerError`] of a weights checkpoint that does not validate or cannot be described, of an end-of-generation, chat marker or warm-up token outside the vocabulary, of a grammar compiler or JSON-object output format that cannot be built, or of an engine that cannot be loaded or started.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaGenerationServerError> {
        let served_model_id = self.variant.served_model_id();
        let chat_dialect = self.variant.chat_dialect();

        future::ready(self.prepared(kernels))
            .and_then(
                |PreparedGenerationServer {
                     loaded_engine,
                     model_tokenizer,
                     end_of_generation_token_ids,
                     chat_marker_token_ids,
                     fixed_text_token_ids,
                     chat_output_marker_token_ids,
                     warmup_token_id,
                     token_constraint_compiler_with_json_object_format,
                 }| async move {
                    loaded_engine
                        .start(EngineWarmup::Generation(GenerationRequest {
                            prompt_token_ids: vec![warmup_token_id],
                            max_generated_token_count: NonZeroUsize::MIN,
                            stop_token_ids: BTreeSet::new(),
                            sampler: Box::new(GreedySampler),
                            output_constraint: OutputConstraint::Unconstrained,
                            log_probability_request: LogProbabilityRequest::Omitted,
                        }))
                        .await
                        .map_err(CudaGenerationServerError::EngineNotStarted)
                        .map(
                            |ReadyCudaEngine {
                                 status_router,
                                 engine_thread,
                                 token_byte_table,
                             }| {
                                let generation_gateway = Arc::new(GenerationGateway::new(
                                    engine_thread.client(),
                                    token_constraint_compiler_with_json_object_format,
                                    Arc::new(token_byte_table),
                                ));

                                MistServer {
                                    router: status_router
                                        .merge(
                                            NativeGenerationApi {
                                                generation_gateway: Arc::clone(&generation_gateway),
                                            }
                                            .into_router(),
                                        )
                                        .merge(
                                            OpenAiApi {
                                                generation_gateway,
                                                served_model_id: served_model_id.to_owned(),
                                                end_of_generation_token_ids:
                                                    end_of_generation_token_ids
                                                        .all_token_ids()
                                                        .clone(),
                                                chat_prompt_renderer: QwenChatPromptRenderer {
                                                    dialect: chat_dialect,
                                                },
                                                model_tokenizer,
                                                chat_marker_token_ids,
                                                fixed_text_token_ids,
                                                chat_output_marker_token_ids,
                                            }
                                            .into_router(),
                                        ),
                                    engine_thread,
                                }
                            },
                        )
                },
            )
            .await
    }

    fn prepared(
        self,
        kernels: CudaKernels,
    ) -> Result<PreparedGenerationServer, CudaGenerationServerError> {
        let Self {
            variant,
            device_profile,
            weight_shard_paths,
            tokenizer:
                OpenedTokenizer {
                    tokenizer_json,
                    model_tokenizer,
                },
        } = self;

        Self::vocabulary(variant, &model_tokenizer).and_then(
            |GenerationVocabulary {
                 end_of_generation_token_ids,
                 chat_marker_token_ids,
                 fixed_text_token_ids,
                 chat_output_marker_token_ids,
                 warmup_token_id,
             }| {
                variant
                    .architecture()
                    .checked_decoder_layout_and_tensor_schemas()
                    .ok_or(CudaGenerationServerError::DecoderLayoutAndTensorSchemasNotDerivable)
                    .and_then(
                        |DecoderLayoutAndTensorSchemas {
                             decoder_layout,
                             tensor_schemas,
                         }| {
                            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                                &tensor_schemas,
                                &weight_shard_paths,
                            )
                            .map_err(CudaGenerationServerError::WeightsCheckpointNotValidated)
                            .map(|checkpoint| CudaModelWeights {
                                decoder_layout,
                                checkpoint,
                            })
                        },
                    )
                    .and_then(|model_weights| {
                        LoadedCudaEngine::load(
                            variant,
                            device_profile,
                            &model_weights,
                            &tokenizer_json,
                            kernels,
                            CudaLogitReadout::Enabled,
                            &CudaHiddenStateReadout::FinalHiddenStates,
                        )
                        .map_err(CudaGenerationServerError::EngineNotLoaded)
                    })
                    .and_then(|loaded_engine| {
                        LlguidanceTokenConstraintFactory::new(
                            &loaded_engine.token_byte_table,
                            &end_of_generation_token_ids,
                        )
                        .map_err(CudaGenerationServerError::GrammarCompilerNotCreatable)
                        .and_then(|token_constraint_compiler| {
                            TokenConstraintCompilerWithJsonObjectFormat::new(
                                token_constraint_compiler,
                            )
                            .map_err(CudaGenerationServerError::JsonObjectFormatNotCompilable)
                            .map(
                                |token_constraint_compiler_with_json_object_format| {
                                    PreparedGenerationServer {
                                        loaded_engine,
                                        model_tokenizer,
                                        end_of_generation_token_ids,
                                        chat_marker_token_ids,
                                        fixed_text_token_ids,
                                        chat_output_marker_token_ids,
                                        warmup_token_id,
                                        token_constraint_compiler_with_json_object_format,
                                    }
                                },
                            )
                        })
                    })
            },
        )
    }

    fn vocabulary(
        variant: &dyn GenerationModelVariant,
        model_tokenizer: &ModelTokenizer,
    ) -> Result<GenerationVocabulary, CudaGenerationServerError> {
        let EndOfGenerationTokenTexts {
            eos_token,
            further_tokens,
        } = variant.end_of_generation_token_texts();
        let mut memoizing_tokenizer = MemoizingTokenizer::new(model_tokenizer);

        memoizing_tokenizer
            .token_id(eos_token)
            .and_then(|eos_token_id| {
                further_tokens
                    .iter()
                    .map(|token| memoizing_tokenizer.token_id(token))
                    .collect::<Result<Vec<u32>, _>>()
                    .map(|further_token_ids| {
                        EndOfGenerationTokenIds::new(eos_token_id, further_token_ids)
                    })
            })
            .map_err(CudaGenerationServerError::EndOfGenerationTokenNotInVocabulary)
            .and_then(|end_of_generation_token_ids| {
                memoizing_tokenizer
                    .token_id(variant.warmup_token_text())
                    .map_err(CudaGenerationServerError::WarmupTokenNotInVocabulary)
                    .and_then(|warmup_token_id| {
                        let chat_marker_token_ids =
                            ChatMarkerTokenIds::new(&mut memoizing_tokenizer);

                        let fixed_text_token_ids = FixedTextTokenIds::new(
                            &QwenChatPromptRenderer {
                                dialect: variant.chat_dialect(),
                            }
                            .fixed_texts(),
                            &mut memoizing_tokenizer,
                        );

                        ChatOutputMarkerTokenIds::new(&chat_marker_token_ids)
                            .map_err(CudaGenerationServerError::ChatOutputMarkersNotInVocabulary)
                            .map(|chat_output_marker_token_ids| GenerationVocabulary {
                                end_of_generation_token_ids,
                                chat_marker_token_ids,
                                fixed_text_token_ids,
                                chat_output_marker_token_ids,
                                warmup_token_id,
                            })
                    })
            })
    }
}
