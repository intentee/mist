use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

#[test]
fn label_the_tokenizer_cannot_encode_is_rejected() {
    assert!(matches!(
        OpenJevLabel::every_label(
            &OpenedTokenizer::open(&tiny_tokenizer_path())
                .unwrap()
                .model_tokenizer
        ),
        Err(OpenJevError::LabelNotEncodable { letter: 'A', .. })
    ));
}
