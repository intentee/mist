use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::fixture_constraint::fixture_constraint;
use crate::fixture_grammar_error::FixtureGrammarError;

/// # Errors
///
/// Returns the [`FixtureGrammarError`] of a grammar that cannot be compiled, consumed or masked.
pub fn allowed_among_fixture_tokens(
    output_grammar: &OutputGrammar,
    consumed_token_ids: &[u32],
) -> Result<[bool; 7], FixtureGrammarError> {
    fixture_constraint(output_grammar, consumed_token_ids)
        .and_then(|mut constraint| {
            constraint
                .compute_allowed_token_ids()
                .map_err(FixtureGrammarError::AllowedTokenIdsNotComputable)
        })
        .map(|allowed_token_ids| {
            [0, 1, 2, 3, 4, 5, 6].map(|token_id| allowed_token_ids.contains(token_id))
        })
}
