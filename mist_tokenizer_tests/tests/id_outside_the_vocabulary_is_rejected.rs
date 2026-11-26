use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

#[test]
fn id_outside_the_vocabulary_is_rejected() {
    assert!(matches!(
        cached_qwen3_5_0_8b_tokenizer()
            .unwrap()
            .decode(&[248_045, u32::MAX]),
        Err(TokenizerError::TokenIdNotInVocabulary { id: u32::MAX })
    ));
}
