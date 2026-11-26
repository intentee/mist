use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[test]
fn prompt_markers_absent_from_the_vocabulary_are_rejected() {
    assert!(matches!(
        KevPromptMarkers::from_tokenizer(
            &ModelTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap()
        ),
        Err(KevError::PromptMarkerNotInVocabulary {
            marker,
            source: TokenizerError::TokenStringNotInVocabulary { token },
        }) if marker == "<|fim_prefix|>" && token == "<|fim_prefix|>"
    ));
}
