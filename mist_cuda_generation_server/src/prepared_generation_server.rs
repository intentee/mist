use mist_chat_output::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_constraint_compiler_with_json_object_format::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;

pub struct PreparedGenerationServer {
    pub loaded_engine: LoadedCudaEngine,
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: EndOfGenerationTokenIds,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub fixed_text_token_ids: FixedTextTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub warmup_token_id: u32,
    pub token_constraint_compiler_with_json_object_format:
        TokenConstraintCompilerWithJsonObjectFormat<LlguidanceTokenConstraintFactory>,
}
