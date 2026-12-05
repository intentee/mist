use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

use crate::byte_level_special_token::ByteLevelSpecialToken;

/// # Errors
///
/// Returns the [`LlguidanceTokenConstraintError`] of a byte vocabulary that llguidance rejects.
pub fn byte_level_vocabulary_factory()
-> Result<LlguidanceTokenConstraintFactory, LlguidanceTokenConstraintError> {
    LlguidanceTokenConstraintFactory::new(
        &TokenByteTable {
            entries: (0..=u8::MAX)
                .map(|byte| TokenBytes::text(vec![byte]))
                .chain(
                    ByteLevelSpecialToken::ALL.map(|marker| TokenBytes::Control {
                        content: marker.token_text().to_owned(),
                    }),
                )
                .collect(),
        },
        &EndOfGenerationTokenIds::new(ByteLevelSpecialToken::MessageEnd.token_id(), []),
    )
}
