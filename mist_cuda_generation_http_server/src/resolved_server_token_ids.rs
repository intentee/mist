use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_decision_codec::option_label_table::OptionLabelTable;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;

pub struct ResolvedServerTokenIds {
    pub end_of_generation_token_ids: EndOfGenerationTokenIds,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub fixed_text_token_ids: FixedTextTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub option_label_table: OptionLabelTable,
    pub warmup_token_id: u32,
}
