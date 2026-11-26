use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn text_that_is_not_one_token_has_no_id() {
    assert!(matches!(
        cached_qwen3_5_0_8b_tokenizer()
            .unwrap()
            .token_id("<|not a token|>"),
        Err(TokenizerError::TokenStringNotInVocabulary { .. })
    ));
}
