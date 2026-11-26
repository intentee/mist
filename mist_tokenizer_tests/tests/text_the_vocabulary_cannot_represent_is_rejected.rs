use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[test]
fn text_the_vocabulary_cannot_represent_is_rejected() {
    assert!(matches!(
        ModelTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .encode("a<b"),
        Err(TokenizerError::TextNotRepresentable { text }) if text == "a<b"
    ));
}
