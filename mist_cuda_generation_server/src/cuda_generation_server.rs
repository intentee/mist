use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_chat_prompt_qwen3_5::qwen3_5_chat_prompt_renderer::Qwen3_5ChatPromptRenderer;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_device_profile::device_profile::DeviceProfile;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_http_native_generation::native_generation_api::NativeGenerationApi;
use mist_http_openai::openai_api::OpenAiApi;
use mist_inference_engine::generation_request::GenerationRequest;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_inference_engine::log_probability_request::LogProbabilityRequest;
use mist_inference_engine::output_constraint::OutputConstraint;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_server::mist_server::MistServer;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::cuda_generation_server_error::CudaGenerationServerError;
use crate::generation_checkpoint_files::GenerationCheckpointFiles;
use crate::generation_vocabulary::GenerationVocabulary;
use crate::loaded_cuda_backend::LoadedCudaBackend;
use crate::prepared_generation_server::PreparedGenerationServer;

pub struct CudaGenerationServer<'variant> {
    pub variant: &'variant dyn GenerationModelVariant,
    pub device_profile: &'variant dyn DeviceProfile,
    pub checkpoint_files: GenerationCheckpointFiles,
}

impl CudaGenerationServer<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaGenerationServerError`] of a tokenizer, vocabulary, capacity plan, backend, engine or grammar compiler that cannot be set up, or of an engine that does not become ready.
    pub async fn start(
        self,
        kernels: CudaKernels,
    ) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaGenerationServerError> {
        let served_model_id = self.variant.served_model_id();
        let PreparedGenerationServer {
            engine_driver,
            capacity_plan,
            model_tokenizer,
            end_of_generation_token_ids,
            token_byte_table,
            token_constraint_compiler,
        } = self.prepared(kernels)?;
        let mut engine_client = engine_driver.client();
        let readiness = engine_client.until_ready().await;
        let generation_gateway = Arc::new(GenerationGateway {
            engine_client: engine_client.clone(),
            token_constraint_compiler,
            token_byte_table: Arc::new(token_byte_table),
        });
        let router = NativeStatusApi {
            engine_client,
            capacity_plan,
        }
        .into_router()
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
                end_of_generation_token_ids,
                chat_prompt_renderer: Qwen3_5ChatPromptRenderer,
                model_tokenizer,
            }
            .into_router(),
        );

        (readiness == EngineReadiness::Ready)
            .then_some(MistServer {
                engine_driver,
                router,
            })
            .ok_or(CudaGenerationServerError::EngineNotReady { readiness })
    }

    fn engine_driver(
        LoadedCudaBackend {
            backend,
            capacity_plan,
        }: LoadedCudaBackend,
        token_byte_table: &TokenByteTable,
        warmup_token_id: u32,
    ) -> Result<EngineDriver<CudaBackend, LlguidanceTokenConstraint>, CudaGenerationServerError>
    {
        InferenceEngine::new(
            backend,
            &capacity_plan,
            token_byte_table.vocabulary_token_ids(),
        )
        .map_err(CudaGenerationServerError::EngineNotBuildable)
        .and_then(|engine| {
            EngineDriver::start(
                engine,
                EngineWarmup::Generation(GenerationRequest {
                    prompt_token_ids: vec![warmup_token_id],
                    max_generated_token_count: NonZeroUsize::MIN,
                    stop_token_ids: BTreeSet::new(),
                    sampler: Box::new(GreedySampler),
                    output_constraint: OutputConstraint::Unconstrained,
                    log_probability_request: LogProbabilityRequest::Omitted,
                }),
            )
            .map_err(CudaGenerationServerError::EngineNotStartable)
        })
    }

    fn loaded_backend(
        variant: &dyn GenerationModelVariant,
        device_profile: &dyn DeviceProfile,
        weight_shard_paths: &[PathBuf],
        kernels: CudaKernels,
    ) -> Result<LoadedCudaBackend, CudaGenerationServerError> {
        let architecture = variant.architecture();

        CudaBackend::backend_profile(architecture, variant.max_context_tokens())
            .map_err(CudaGenerationServerError::BackendProfileNotComputable)
            .and_then(|backend_profile| {
                CapacityPlan::with_most_state_slots(variant, device_profile, &backend_profile)
                    .map_err(CudaGenerationServerError::CapacityPlanNotFitting)
            })
            .and_then(|capacity_plan| {
                CudaBackend::load(kernels, architecture, weight_shard_paths, &capacity_plan)
                    .map_err(CudaGenerationServerError::BackendNotLoadable)
                    .map(|backend| LoadedCudaBackend {
                        backend,
                        capacity_plan,
                    })
            })
    }

    fn prepared(
        self,
        kernels: CudaKernels,
    ) -> Result<PreparedGenerationServer, CudaGenerationServerError> {
        let Self {
            variant,
            device_profile,
            checkpoint_files:
                GenerationCheckpointFiles {
                    weight_shard_paths,
                    tokenizer_path,
                },
        } = self;

        Self::vocabulary(variant, &tokenizer_path).and_then(
            |GenerationVocabulary {
                 model_tokenizer,
                 end_of_generation_token_ids,
             }| {
                Self::loaded_backend(variant, device_profile, &weight_shard_paths, kernels)
                    .and_then(|loaded_backend| {
                        usize::try_from(loaded_backend.backend.embedding_row_count())
                            .map_err(CudaGenerationServerError::EmbeddingRowsExceedUsize)
                            .and_then(|logit_count| {
                                TokenByteTable::from_tokenizer_file(&tokenizer_path, logit_count)
                                    .map_err(CudaGenerationServerError::TokenByteTableNotReadable)
                            })
                            .and_then(|token_byte_table| {
                                LlguidanceTokenConstraintFactory::new(
                                    &token_byte_table,
                                    &end_of_generation_token_ids,
                                )
                                .map_err(CudaGenerationServerError::GrammarCompilerNotCreatable)
                                .and_then(
                                    |token_constraint_compiler| {
                                        let capacity_plan = loaded_backend.capacity_plan;

                                        end_of_generation_token_ids
                                            .first()
                                            .copied()
                                            .ok_or(
                                                CudaGenerationServerError::NoEndOfGenerationToken,
                                            )
                                            .and_then(|warmup_token_id| {
                                                Self::engine_driver(
                                                    loaded_backend,
                                                    &token_byte_table,
                                                    warmup_token_id,
                                                )
                                            })
                                            .map(|engine_driver| PreparedGenerationServer {
                                                engine_driver,
                                                capacity_plan,
                                                model_tokenizer,
                                                end_of_generation_token_ids,
                                                token_byte_table,
                                                token_constraint_compiler,
                                            })
                                    },
                                )
                            })
                    })
            },
        )
    }

    fn vocabulary(
        variant: &dyn GenerationModelVariant,
        tokenizer_path: &Path,
    ) -> Result<GenerationVocabulary, CudaGenerationServerError> {
        ModelTokenizer::open(tokenizer_path)
            .map_err(CudaGenerationServerError::TokenizerNotOpenable)
            .and_then(|model_tokenizer| {
                variant
                    .end_of_generation_token_texts()
                    .iter()
                    .map(|token| model_tokenizer.token_id(token))
                    .collect::<Result<BTreeSet<u32>, _>>()
                    .map_err(CudaGenerationServerError::EndOfGenerationTokenNotInVocabulary)
                    .map(|end_of_generation_token_ids| GenerationVocabulary {
                        model_tokenizer,
                        end_of_generation_token_ids,
                    })
            })
    }
}
