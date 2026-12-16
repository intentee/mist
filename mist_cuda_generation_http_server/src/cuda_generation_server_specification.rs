use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend_qwen4_cuda::qwen4_backend_capacity::Qwen4BackendCapacity;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_continuous_batching_engine::decision_scheduling_policy::DecisionSchedulingPolicy;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_continuous_batching_engine::output_constraint::OutputConstraint;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_cuda_loaded_engine::loaded_cuda_engine_specification::LoadedCudaEngineSpecification;
use mist_cuda_warmed_up_engine_thread::ready_cuda_engine::ReadyCudaEngine;
use mist_decision_codec::decision_prompt_encoder::DecisionPromptEncoder;
use mist_decision_codec::option_label_table::OptionLabelTable;
use mist_device_profile::device_profile::DeviceProfile;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_http_decision::decision_api::DecisionApi;
use mist_http_native_generation::native_generation_api::NativeGenerationApi;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_http_openai::chat_control_token_mask::ChatControlTokenMask;
use mist_http_openai::openai_api::OpenAiApi;
use mist_http_openai::required_chat_sampling::RequiredChatSampling;
use mist_http_openai::required_sampling_parameters::RequiredSamplingParameters;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::startup_execution_plan::StartupExecutionPlan;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::cuda_generation_server_error::CudaGenerationServerError;
use crate::loaded_generation_server::LoadedGenerationServer;
use crate::resolved_server_token_ids::ResolvedServerTokenIds;

pub struct CudaGenerationServerSpecification<'model> {
    pub served_model_id: &'static str,
    pub max_context_tokens: u64,
    pub primary_end_of_generation_token_text: &'static str,
    pub further_end_of_generation_token_texts: &'static [&'static str],
    pub warmup_token_text: &'static str,
    pub dimensions: Qwen4ModelDimensions,
    pub precision: Qwen4CheckpointPrecision,
    pub capacity: Qwen4BackendCapacity,
    pub startup_execution_plan: Option<StartupExecutionPlan>,
    pub decision_scheduling_policy: DecisionSchedulingPolicy,
    pub tensor_schemas: ConsumedAndIgnoredTensorSchemas,
    pub device_profile: &'model dyn DeviceProfile,
    pub weight_shard_paths: Vec<PathBuf>,
    pub tokenizer: OpenedTokenizer,
}

impl CudaGenerationServerSpecification<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaGenerationServerError`] of a weights checkpoint that does not validate, of an end-of-generation, chat marker or warm-up token outside the vocabulary, of a grammar compiler or JSON-object output format that cannot be built, or of an engine that cannot be loaded or started.
    pub async fn start(
        self,
        kernels: KernelFamilies,
    ) -> Result<MistServer<Qwen4CudaBackend, LlguidanceTokenConstraint>, CudaGenerationServerError>
    {
        let served_model_id = self.served_model_id;
        let decision_scheduling_policy = self.decision_scheduling_policy;

        Box::pin(future::ready(self.load(kernels)).and_then(
            |LoadedGenerationServer {
                 loaded_engine,
                 model_tokenizer,
                 end_of_generation_token_ids,
                 chat_marker_token_ids,
                 fixed_text_token_ids,
                 chat_output_marker_token_ids,
                 option_label_table,
                 tokens_per_kv_page,
                 warmup_token_id,
                 token_constraint_compiler,
             }| async move {
                ReadyCudaEngine::start(
                    loaded_engine,
                    Self::engine_warmup(warmup_token_id),
                    decision_scheduling_policy,
                )
                .await
                .map_err(CudaGenerationServerError::EngineNotStarted)
                .map(
                    |ReadyCudaEngine {
                         engine_thread,
                         capacity_plan,
                         token_byte_table,
                     }| {
                        let generation_gateway = Arc::new(GenerationGateway::new(
                            engine_thread.client(),
                            token_constraint_compiler,
                            Arc::new(token_byte_table),
                        ));

                        let end_of_generation_token_ids =
                            end_of_generation_token_ids.all_token_ids().clone();
                        let chat_control_token_mask = ChatControlTokenMask::new(
                            &generation_gateway.token_byte_table,
                            &end_of_generation_token_ids,
                            chat_output_marker_token_ids.think_end,
                        );

                        let required_chat_sampling = RequiredChatSampling::qwen4_official();
                        MistServer {
                            capacity_plan,
                            model_api_router: NativeGenerationApi {
                                generation_gateway: Arc::clone(&generation_gateway),
                            }
                            .into_router()
                            .merge(
                                DecisionApi {
                                    generation_gateway: Arc::clone(&generation_gateway),
                                    served_model_id: served_model_id.to_owned(),
                                    end_of_generation_token_ids: end_of_generation_token_ids
                                        .clone(),
                                    thinking_end_token_id: chat_output_marker_token_ids.think_end,
                                    escalation_max_generated_tokens: NonZeroUsize::MIN
                                        .saturating_add(4_095),
                                    escalation_token_sampling:
                                        RequiredSamplingParameters::qwen4_thinking()
                                            .token_sampling(0),
                                    prompt_encoder: DecisionPromptEncoder {
                                        chat_prompt_renderer: QwenChatPromptRenderer,
                                        model_tokenizer: model_tokenizer.clone(),
                                        chat_marker_token_ids,
                                        fixed_text_token_ids: fixed_text_token_ids.clone(),
                                        label_table: option_label_table,
                                        tokens_per_kv_page,
                                    },
                                }
                                .into_router(),
                            )
                            .merge(
                                OpenAiApi {
                                    generation_gateway,
                                    served_model_id: served_model_id.to_owned(),
                                    end_of_generation_token_ids,
                                    chat_prompt_renderer: QwenChatPromptRenderer,
                                    model_tokenizer,
                                    chat_marker_token_ids,
                                    fixed_text_token_ids,
                                    chat_output_marker_token_ids,
                                    chat_control_token_mask,
                                    required_chat_sampling,
                                    tokens_per_kv_page,
                                    next_chat_seed: AtomicU64::new(1),
                                }
                                .into_router(),
                            ),
                            engine_thread,
                        }
                    },
                )
            },
        ))
        .await
    }

    fn engine_warmup(warmup_token_id: u32) -> EngineWarmup<LlguidanceTokenConstraint> {
        EngineWarmup::Generation(GenerationRequest {
            prompt_token_ids: vec![warmup_token_id],
            max_generated_token_count: NonZeroUsize::MIN,
            stop_token_ids: BTreeSet::new(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: Box::new(GreedySampler),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request: LogProbabilityRequest::Omitted,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        })
    }

    fn load(
        self,
        kernels: KernelFamilies,
    ) -> Result<LoadedGenerationServer, CudaGenerationServerError> {
        let Self {
            served_model_id,
            max_context_tokens,
            primary_end_of_generation_token_text,
            further_end_of_generation_token_texts,
            warmup_token_text,
            dimensions,
            precision,
            capacity,
            startup_execution_plan,
            decision_scheduling_policy: _,
            tensor_schemas,
            device_profile,
            weight_shard_paths,
            tokenizer:
                OpenedTokenizer {
                    tokenizer_json,
                    model_tokenizer,
                },
        } = self;

        Self::resolve_token_ids(
            primary_end_of_generation_token_text,
            further_end_of_generation_token_texts,
            warmup_token_text,
            &model_tokenizer,
            Qwen4CudaBackend::selected_logit_column_capacity(dimensions.vocabulary_size),
        )
        .and_then(
            |ResolvedServerTokenIds {
                 end_of_generation_token_ids,
                 chat_marker_token_ids,
                 fixed_text_token_ids,
                 chat_output_marker_token_ids,
                 option_label_table,
                 warmup_token_id,
             }| {
                let tokens_per_kv_page =
                    NonZeroUsize::new(capacity.tokens_per_kv_page.get() as usize)
                        .unwrap_or(NonZeroUsize::MIN);
                ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                    &tensor_schemas,
                    &weight_shard_paths,
                )
                .map_err(CudaGenerationServerError::WeightsCheckpointNotValidated)
                .and_then(|checkpoint| {
                    LoadedCudaEngine::load(
                        LoadedCudaEngineSpecification {
                            served_model_id,
                            max_context_tokens,
                            dimensions,
                            precision,
                            capacity,
                            startup_execution_plan,
                        },
                        device_profile,
                        &checkpoint,
                        &tokenizer_json,
                        kernels,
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
                        TokenConstraintCompilerWithJsonObjectFormat::new(token_constraint_compiler)
                            .map_err(CudaGenerationServerError::JsonObjectFormatNotCompilable)
                            .map(|token_constraint_compiler| LoadedGenerationServer {
                                loaded_engine,
                                model_tokenizer,
                                end_of_generation_token_ids,
                                chat_marker_token_ids,
                                fixed_text_token_ids,
                                chat_output_marker_token_ids,
                                option_label_table,
                                tokens_per_kv_page,
                                warmup_token_id,
                                token_constraint_compiler,
                            })
                    })
                })
            },
        )
    }

    fn resolve_token_ids(
        primary_end_of_generation_token_text: &'static str,
        further_end_of_generation_token_texts: &'static [&'static str],
        warmup_token_text: &'static str,
        model_tokenizer: &ModelTokenizer,
        max_selected_logit_columns: usize,
    ) -> Result<ResolvedServerTokenIds, CudaGenerationServerError> {
        let mut memoizing_tokenizer = MemoizingTokenizer::new(model_tokenizer);

        memoizing_tokenizer
            .token_id(primary_end_of_generation_token_text)
            .and_then(|primary_end_of_generation_token_id| {
                further_end_of_generation_token_texts
                    .iter()
                    .map(|token| memoizing_tokenizer.token_id(token))
                    .collect::<Result<Vec<u32>, _>>()
                    .map(|further_token_ids| {
                        EndOfGenerationTokenIds::new(
                            primary_end_of_generation_token_id,
                            further_token_ids,
                        )
                    })
            })
            .map_err(CudaGenerationServerError::EndOfGenerationTokenNotInVocabulary)
            .and_then(|end_of_generation_token_ids| {
                memoizing_tokenizer
                    .token_id(warmup_token_text)
                    .map_err(CudaGenerationServerError::WarmupTokenNotInVocabulary)
                    .and_then(|warmup_token_id| {
                        let chat_marker_token_ids =
                            ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
                        let fixed_text_token_ids = FixedTextTokenIds::new(
                            &QwenChatPromptRenderer.fixed_texts(),
                            &mut memoizing_tokenizer,
                        );

                        ChatOutputMarkerTokenIds::new(&chat_marker_token_ids)
                            .map_err(CudaGenerationServerError::ChatOutputMarkersNotInVocabulary)
                            .and_then(|chat_output_marker_token_ids| {
                                OptionLabelTable::from_tokenizer_with_column_limit(
                                    model_tokenizer,
                                    max_selected_logit_columns,
                                )
                                .map_err(CudaGenerationServerError::DecisionLabelTableNotCreatable)
                                .map(|option_label_table| {
                                    ResolvedServerTokenIds {
                                        end_of_generation_token_ids,
                                        chat_marker_token_ids,
                                        fixed_text_token_ids,
                                        chat_output_marker_token_ids,
                                        option_label_table,
                                        warmup_token_id,
                                    }
                                })
                            })
                    })
            })
    }
}
