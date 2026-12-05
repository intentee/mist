use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

#[test]
fn end_of_generation_token_outside_the_vocabulary_is_rejected() {
    assert!(matches!(
        LlguidanceTokenConstraintFactory::new(
            &TokenByteTable {
                entries: vec![TokenBytes::text(b"a".to_vec())]
            },
            &EndOfGenerationTokenIds::new(1, [])
        ),
        Err(
            LlguidanceTokenConstraintError::EndOfGenerationTokenIdOutsideVocabulary {
                token_id: 1,
                vocabulary_size: 1,
            }
        )
    ));
}
