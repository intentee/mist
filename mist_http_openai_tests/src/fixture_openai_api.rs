use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_chat_prompt_qwen3_5::qwen3_5_chat_prompt_renderer::Qwen3_5ChatPromptRenderer;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_http_openai::openai_api::OpenAiApi;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;
use crate::tiny_served_model_id::tiny_served_model_id;

/// # Errors
///
/// Returns [`TinyOpenAiApiRouterError::TokenizerNotOpenable`] when the tokenizer fixture cannot be opened.
pub fn fixture_openai_api(
    generation_gateway: Arc<GenerationGateway<ReferenceBackend, LlguidanceTokenConstraintFactory>>,
    tokenizer_path: &Path,
    end_of_generation_token_ids: BTreeSet<u32>,
) -> Result<
    OpenAiApi<ReferenceBackend, LlguidanceTokenConstraintFactory, Qwen3_5ChatPromptRenderer>,
    TinyOpenAiApiRouterError,
> {
    ModelTokenizer::open(tokenizer_path)
        .map(|model_tokenizer| OpenAiApi {
            generation_gateway,
            served_model_id: tiny_served_model_id().to_owned(),
            end_of_generation_token_ids,
            chat_prompt_renderer: Qwen3_5ChatPromptRenderer,
            model_tokenizer,
        })
        .map_err(TinyOpenAiApiRouterError::TokenizerNotOpenable)
}
