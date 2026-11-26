use serde::Serialize;

use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NativeGenerationResponse {
    pub generation_id: u64,
    pub generated_tokens: Vec<GeneratedToken>,
    pub finish_reason: FinishReason,
}
