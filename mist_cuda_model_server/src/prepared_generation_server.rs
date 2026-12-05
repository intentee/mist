use std::collections::BTreeSet;

use mist_chat_output::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_output_format_compiler::output_format_compiler::OutputFormatCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::loaded_cuda_engine::LoadedCudaEngine;

pub struct PreparedGenerationServer {
    pub loaded_engine: LoadedCudaEngine,
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: BTreeSet<u32>,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub warmup_token_id: u32,
    pub output_format_compiler: OutputFormatCompiler<LlguidanceTokenConstraintFactory>,
}
