use serde_json::json;

use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_decision_openjev_tests::byte_level_tokenizer_with_normalizer::byte_level_tokenizer_with_normalizer;

#[test]
fn labels_that_encode_to_the_same_token_are_rejected() {
    assert!(matches!(
        OpenJevLabel::every_label(
            &byte_level_tokenizer_with_normalizer(json!({"type": "Lowercase"})).unwrap()
        ),
        Err(OpenJevError::LabelTokenIdDuplicated {
            letter: 'a',
            token_id: 97
        })
    ));
}
