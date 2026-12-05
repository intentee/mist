use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

/// # Errors
///
/// Returns the [`LlguidanceTokenConstraintError`] of a fixture vocabulary that llguidance rejects.
pub fn fixture_vocabulary_factory()
-> Result<LlguidanceTokenConstraintFactory, LlguidanceTokenConstraintError> {
    LlguidanceTokenConstraintFactory::new(
        &TokenByteTable {
            entries: [b"a".as_slice(), b"b", b"c", b"ab", b"{", b"}"]
                .into_iter()
                .map(|bytes| TokenBytes::text(bytes.to_vec()))
                .chain([TokenBytes::Control {
                    content: "<end>".to_owned(),
                }])
                .collect(),
        },
        &EndOfGenerationTokenIds::new(6, []),
    )
}
