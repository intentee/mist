use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use mist_backend::backend::Backend;
use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_http_openai::chat_control_token_mask::ChatControlTokenMask;
use mist_http_openai::openai_api::OpenAiApi;
use mist_http_openai::required_chat_sampling::RequiredChatSampling;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;
use crate::tiny_served_model_id::tiny_served_model_id;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tokenizer fixture that cannot be read or opened.
pub fn fixture_openai_api<TBackend>(
    generation_gateway: Arc<GenerationGateway<TBackend, LlguidanceTokenConstraintFactory>>,
    tokenizer_path: &Path,
    end_of_generation_token_ids: BTreeSet<u32>,
) -> Result<
    OpenAiApi<TBackend, LlguidanceTokenConstraintFactory, QwenChatPromptRenderer>,
    TinyOpenAiApiRouterError,
>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
{
    OpenedTokenizer::open(tokenizer_path)
        .map(
            |OpenedTokenizer {
                 model_tokenizer, ..
             }| model_tokenizer,
        )
        .map_err(TinyOpenAiApiRouterError::TokenizerNotOpenable)
        .and_then(|model_tokenizer| {
            let chat_prompt_renderer = QwenChatPromptRenderer;
            let mut memoizing_tokenizer = MemoizingTokenizer::new(&model_tokenizer);
            let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
            let fixed_text_token_ids = FixedTextTokenIds::new(
                &chat_prompt_renderer.fixed_texts(),
                &mut memoizing_tokenizer,
            );

            ChatOutputMarkerTokenIds::new(&chat_marker_token_ids)
                .map_err(TinyOpenAiApiRouterError::ChatOutputMarkersNotInVocabulary)
                .map(|chat_output_marker_token_ids| {
                    let chat_control_token_mask = ChatControlTokenMask::new(
                        &generation_gateway.token_byte_table,
                        &end_of_generation_token_ids,
                        chat_output_marker_token_ids.think_end,
                    );

                    OpenAiApi {
                        generation_gateway,
                        served_model_id: tiny_served_model_id().to_owned(),
                        end_of_generation_token_ids,
                        chat_prompt_renderer,
                        model_tokenizer,
                        chat_marker_token_ids,
                        fixed_text_token_ids,
                        chat_output_marker_token_ids,
                        chat_control_token_mask,
                        required_chat_sampling: RequiredChatSampling::qwen4_official(),
                        tokens_per_kv_page: NonZeroUsize::MIN.saturating_add(1),
                        next_chat_seed: AtomicU64::new(1),
                    }
                })
        })
}
