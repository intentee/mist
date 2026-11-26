use std::error::Error;

use crate::output_grammar::OutputGrammar;
use crate::token_constraint::TokenConstraint;

pub trait TokenConstraintCompiler {
    type TokenConstraint: TokenConstraint;
    type Error: Error;

    /// # Errors
    ///
    /// Returns the compiler's error when the grammar is not valid.
    fn compile(&self, output_grammar: &OutputGrammar)
    -> Result<Self::TokenConstraint, Self::Error>;
}
