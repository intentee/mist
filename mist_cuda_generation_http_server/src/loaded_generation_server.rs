use std::num::NonZeroUsize;

use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_decision_codec::option_label_table::OptionLabelTable;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;

pub struct LoadedGenerationServer {
    pub loaded_engine: LoadedCudaEngine,
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: EndOfGenerationTokenIds,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub fixed_text_token_ids: FixedTextTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub option_label_table: OptionLabelTable,
    pub tokens_per_kv_page: NonZeroUsize,
    pub warmup_token_id: u32,
    pub token_constraint_compiler:
        TokenConstraintCompilerWithJsonObjectFormat<LlguidanceTokenConstraintFactory>,
}
