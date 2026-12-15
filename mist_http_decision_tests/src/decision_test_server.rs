use std::collections::BTreeSet;
use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;

use axum::Router;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_decision_codec::decision_prompt_encoder::DecisionPromptEncoder;
use mist_decision_codec::option_label_table::OptionLabelTable;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_http_decision::decision_api::DecisionApi;
use mist_http_openai_tests::scripted_byte_level_backend::ScriptedByteLevelBackend;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

use crate::decision_test_server_error::DecisionTestServerError;
use crate::faulty_selected_logit_backend::FaultySelectedLogitBackend;

/// In-process test server wrapping `DecisionApi` over an engine thread.
pub struct DecisionTestServer<TBackend: Backend<Error: Send + 'static> + Send + 'static> {
    pub router: Router,
    pub engine_thread: EngineThread<TBackend, LlguidanceTokenConstraint>,
}

impl<TBackend> DecisionTestServer<TBackend>
where
    TBackend: Backend<Error = Infallible> + Send + 'static,
{
    async fn start_with_backend(
        build_backend: impl FnOnce(Arc<AllowedTokenIdSet>) -> TBackend,
        capacity_plan: &CapacityPlan,
        escalation_max_generated_tokens: NonZeroUsize,
    ) -> Result<Self, DecisionTestServerError<TBackend>> {
        let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
            .map_err(DecisionTestServerError::Tokenizer)?;
        let token_byte_table = TokenByteTable::new(&opened.tokenizer_json, 272)
            .map_err(DecisionTestServerError::TokenByteTable)?;
        let backend = build_backend(Arc::new(token_byte_table.vocabulary_token_ids()));
        let end_of_turn_id = opened
            .model_tokenizer
            .token_id("<|im_end|>")
            .map_err(DecisionTestServerError::Tokenizer)?;
        let end_of_generation_ids = EndOfGenerationTokenIds::new(end_of_turn_id, []);
        let raw_compiler =
            LlguidanceTokenConstraintFactory::new(&token_byte_table, &end_of_generation_ids)
                .map_err(DecisionTestServerError::GrammarCompiler)?;
        let compiler = TokenConstraintCompilerWithJsonObjectFormat::new(raw_compiler)
            .map_err(DecisionTestServerError::JsonObjectConstraint)?;
        let mut memo = MemoizingTokenizer::new(&opened.model_tokenizer);
        let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memo);
        let fixed_text_token_ids =
            FixedTextTokenIds::new(&QwenChatPromptRenderer.fixed_texts(), &mut memo);
        let chat_output_marker_token_ids = ChatOutputMarkerTokenIds::new(&chat_marker_token_ids)
            .map_err(DecisionTestServerError::ChatOutputMarkers)?;
        let option_label_table = OptionLabelTable::from_tokenizer(&opened.model_tokenizer)
            .map_err(DecisionTestServerError::DecisionCodec)?;

        let profile = backend.profile();
        let plan = InferenceEnginePlan::new::<Infallible>(capacity_plan, &profile)
            .map_err(DecisionTestServerError::Engine)?;
        let engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan)
            .map_err(DecisionTestServerError::Engine)?;
        let engine_thread = EngineThread::start(
            engine,
            EngineWarmup::Generation(greedy_generation_request(vec![65], NonZeroUsize::MIN)),
        )
        .map_err(DecisionTestServerError::EngineThread)?
        .until_ready()
        .await
        .map_err(DecisionTestServerError::EngineThread)?;
        let gateway = Arc::new(GenerationGateway::new(
            engine_thread.client(),
            compiler,
            Arc::new(token_byte_table),
        ));
        let router = DecisionApi {
            generation_gateway: gateway,
            served_model_id: "qwen4-test".to_owned(),
            end_of_generation_token_ids: BTreeSet::from([end_of_turn_id]),
            thinking_end_token_id: chat_output_marker_token_ids.think_end,
            escalation_max_generated_tokens,
            escalation_token_sampling: TokenSampling::Greedy,
            prompt_encoder: DecisionPromptEncoder {
                chat_prompt_renderer: QwenChatPromptRenderer,
                model_tokenizer: opened.model_tokenizer,
                chat_marker_token_ids,
                fixed_text_token_ids,
                label_table: option_label_table,
                tokens_per_kv_page: NonZeroUsize::new(
                    usize::try_from(profile.tokens_per_kv_page.get()).unwrap_or(1),
                )
                .unwrap_or(NonZeroUsize::MIN),
            },
        }
        .into_router();
        Ok(Self {
            router,
            engine_thread,
        })
    }
}

impl DecisionTestServer<ScriptedByteLevelBackend> {
    /// Starts an in-process `DecisionApi` backed by scripted byte-level outputs.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionTestServerError`] when tokenizer, compiler, or engine initialization fails.
    pub async fn start(
        scripted_token_ids: Vec<u32>,
        escalation_max_generated_tokens: NonZeroUsize,
    ) -> Result<Self, DecisionTestServerError<ScriptedByteLevelBackend>> {
        let mut capacity_plan = tiny_byte_level_capacity_plan();
        capacity_plan.kv_page_count = 128;
        capacity_plan.max_kv_pages_per_sequence = 64;
        capacity_plan.served_context_tokens = 1_024;
        Self::start_with_backend(
            |vocabulary_token_ids| {
                ScriptedByteLevelBackend::new(scripted_token_ids, vocabulary_token_ids)
            },
            &capacity_plan,
            escalation_max_generated_tokens,
        )
        .await
    }
}

impl DecisionTestServer<FaultySelectedLogitBackend> {
    /// Starts an in-process `DecisionApi` backed by a faulty backend omitting selected logits.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionTestServerError`] when tokenizer, compiler, or engine initialization fails.
    pub async fn start_faulty() -> Result<Self, DecisionTestServerError<FaultySelectedLogitBackend>>
    {
        let mut capacity_plan = tiny_byte_level_capacity_plan();
        capacity_plan.kv_page_count = 128;
        capacity_plan.max_kv_pages_per_sequence = 64;
        capacity_plan.step_token_budget = 512;
        capacity_plan.served_context_tokens = 1_024;
        Self::start_with_backend(
            |vocabulary_token_ids| FaultySelectedLogitBackend {
                vocabulary_token_ids,
            },
            &capacity_plan,
            NonZeroUsize::MIN.saturating_add(31),
        )
        .await
    }
}
