use mist_chat_output::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

pub struct GenerationVocabulary {
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: EndOfGenerationTokenIds,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub warmup_token_id: u32,
}
