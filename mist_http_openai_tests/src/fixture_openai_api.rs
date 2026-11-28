use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_chat_output::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt_qwen3_5::qwen3_5_chat_dialect::Qwen3_5ChatDialect;
use mist_chat_prompt_qwen3_5::qwen3_5_chat_prompt_renderer::Qwen3_5ChatPromptRenderer;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_http_openai::openai_api::OpenAiApi;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;
use crate::tiny_served_model_id::tiny_served_model_id;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tokenizer fixture that cannot be read or opened.
pub fn fixture_openai_api(
    generation_gateway: Arc<GenerationGateway<ReferenceBackend, LlguidanceTokenConstraintFactory>>,
    tokenizer_path: &Path,
    end_of_generation_token_ids: BTreeSet<u32>,
) -> Result<
    OpenAiApi<ReferenceBackend, LlguidanceTokenConstraintFactory, Qwen3_5ChatPromptRenderer>,
    TinyOpenAiApiRouterError,
> {
    TokenizerJson::read(tokenizer_path)
        .map_err(TinyOpenAiApiRouterError::TokenizerJsonNotReadable)
        .and_then(|tokenizer_json| {
            ModelTokenizer::new(&tokenizer_json)
                .map_err(TinyOpenAiApiRouterError::TokenizerNotOpenable)
        })
        .and_then(|model_tokenizer| {
            let chat_marker_token_ids = ChatMarkerTokenIds::new(&model_tokenizer);

            ChatOutputMarkerTokenIds::new(&chat_marker_token_ids)
                .map_err(TinyOpenAiApiRouterError::ChatOutputMarkersNotInVocabulary)
                .map(|chat_output_marker_token_ids| OpenAiApi {
                    generation_gateway,
                    served_model_id: tiny_served_model_id().to_owned(),
                    end_of_generation_token_ids,
                    chat_prompt_renderer: Qwen3_5ChatPromptRenderer {
                        dialect: Qwen3_5ChatDialect::Qwen3_5,
                    },
                    model_tokenizer,
                    chat_marker_token_ids,
                    chat_output_marker_token_ids,
                })
        })
}
