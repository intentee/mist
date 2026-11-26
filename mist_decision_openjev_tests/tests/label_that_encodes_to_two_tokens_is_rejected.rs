use serde_json::json;

use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_decision_openjev_tests::byte_level_tokenizer_with_normalizer::byte_level_tokenizer_with_normalizer;

#[test]
fn label_that_encodes_to_two_tokens_is_rejected() {
    assert!(matches!(
        OpenJevLabel::every_label(
            &byte_level_tokenizer_with_normalizer(
                json!({"type": "Replace", "pattern": {"String": "A"}, "content": "AA"})
            )
            .unwrap()
        ),
        Err(OpenJevError::LabelNotSingleToken { letter: 'A', token_ids }) if token_ids == [65, 65]
    ));
}
