use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_id::GenerationId;

#[derive(Clone, Debug, PartialEq)]
pub struct CompletedGeneration {
    pub generation_id: GenerationId,
    pub generated_tokens: Vec<GeneratedToken>,
    pub finish_reason: FinishReason,
}
