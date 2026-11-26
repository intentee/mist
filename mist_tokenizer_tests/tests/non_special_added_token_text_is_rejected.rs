use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn non_special_added_token_text_is_rejected() {
    assert!(matches!(
        cached_qwen3_5_0_8b_tokenizer()
            .unwrap()
            .encode("before <think> after"),
        Err(TokenizerError::AddedTokenInText {
            token_id: 248_068,
            ..
        })
    ));
}
