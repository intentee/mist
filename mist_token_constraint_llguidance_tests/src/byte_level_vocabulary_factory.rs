use std::collections::BTreeSet;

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
                .map(|byte| TokenBytes::Text { bytes: vec![byte] })
                .chain(
                    ByteLevelSpecialToken::ALL.map(|marker| TokenBytes::Control {
                        bytes: marker.token_text().as_bytes().to_vec(),
                    }),
                )
                .collect(),
        },
        &BTreeSet::from([ByteLevelSpecialToken::MessageEnd.token_id()]),
    )
}
