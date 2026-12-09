use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn prompt_markers_absent_from_the_vocabulary_are_rejected() {
    assert!(matches!(
        KevPromptMarkers::from_tokenizer(
            &OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap().model_tokenizer
        ),
        Err(KevError::PromptMarkerNotInVocabulary {
            marker,
            source: TokenizerError::TokenStringNotInVocabulary { token },
        }) if marker == "<|fim_prefix|>" && token == "<|fim_prefix|>"
    ));
}
