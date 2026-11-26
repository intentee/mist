use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

#[test]
fn label_the_tokenizer_cannot_encode_is_rejected() {
    assert!(matches!(
        OpenJevLabel::every_label(&ModelTokenizer::open(&tiny_tokenizer_path()).unwrap()),
        Err(OpenJevError::LabelNotEncodable { letter: 'A', .. })
    ));
}
