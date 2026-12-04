use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[test]
fn kev_prompt_format_with_a_tokenizer_that_cannot_encode_its_option_names_fails() {
    assert!(matches!(
        tiny_kev_prompt(
            &OpenedTokenizer::open(&tiny_tokenizer_path()).unwrap().model_tokenizer
        ),
        Err(KevError::FixedPromptTextNotEncodable(
            TokenizerError::TextNotRepresentable { text }
        )) if text == "yes"
    ));
}
