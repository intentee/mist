use thiserror::Error;

use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum FixtureGrammarError {
    #[error("the allowed token ids cannot be computed")]
    AllowedTokenIdsNotComputable(#[source] LlguidanceTokenConstraintError),
    #[error("the fixture vocabulary factory cannot be created")]
    FactoryNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the grammar cannot be compiled")]
    GrammarNotCompilable(#[source] LlguidanceTokenConstraintError),
    #[error("a consumed token was rejected")]
    TokenRejected(#[source] LlguidanceTokenConstraintError),
}
