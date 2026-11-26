use std::collections::BTreeSet;

use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

#[test]
fn vocabulary_without_end_of_generation_tokens_is_rejected() {
    assert!(matches!(
        LlguidanceTokenConstraintFactory::new(
            &TokenByteTable {
                entries: vec![TokenBytes::Text {
                    bytes: b"a".to_vec()
                }]
            },
            &BTreeSet::new()
        ),
        Err(LlguidanceTokenConstraintError::NoEndOfGenerationTokenId)
    ));
}
