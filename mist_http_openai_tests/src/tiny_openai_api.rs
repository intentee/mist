use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_http_openai::openai_api::OpenAiApi;
use mist_token_byte_table_tests::tiny_end_of_generation_token_ids::tiny_end_of_generation_token_ids;
use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

use crate::fixture_openai_api::fixture_openai_api;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns [`TinyOpenAiApiRouterError::TokenizerNotOpenable`] when the tiny tokenizer cannot be opened.
pub fn tiny_openai_api(
    generation_gateway: Arc<GenerationGateway<ReferenceBackend, LlguidanceTokenConstraintFactory>>,
) -> Result<
    OpenAiApi<ReferenceBackend, LlguidanceTokenConstraintFactory, QwenChatPromptRenderer>,
    TinyOpenAiApiRouterError,
> {
    fixture_openai_api(
        generation_gateway,
        &tiny_tokenizer_path(),
        tiny_end_of_generation_token_ids().all_token_ids().clone(),
    )
}
