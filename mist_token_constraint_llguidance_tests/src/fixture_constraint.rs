use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::fixture_grammar_error::FixtureGrammarError;
use crate::fixture_vocabulary_factory::fixture_vocabulary_factory;

/// # Errors
///
/// Returns the [`FixtureGrammarError`] of a grammar that cannot be compiled for the fixture vocabulary or that rejects a consumed token.
pub fn fixture_constraint(
    output_grammar: &OutputGrammar,
    consumed_token_ids: &[u32],
) -> Result<LlguidanceTokenConstraint, FixtureGrammarError> {
    fixture_vocabulary_factory()
        .map_err(FixtureGrammarError::FactoryNotCreatable)
        .and_then(|factory| {
            factory
                .compile(output_grammar)
                .map_err(FixtureGrammarError::GrammarNotCompilable)
        })
        .and_then(|mut constraint| {
            consumed_token_ids
                .iter()
                .try_for_each(|token_id| constraint.consume_token_id(*token_id))
                .map(|()| constraint)
                .map_err(FixtureGrammarError::TokenRejected)
        })
}
