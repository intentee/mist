use std::error::Error;

use mist_backend::backend::Backend;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::generation_gateway_error::GenerationGatewayError;

pub struct GrammarReplay<TTokenConstraint> {
    pub token_constraint: TTokenConstraint,
}

impl<TTokenConstraint: TokenConstraint<Error: Error>> GrammarReplay<TTokenConstraint> {
    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::GeneratedTokenRejectedOnReplay`] when the grammar does not accept the generated token it accepted during generation.
    pub fn push_token_id<TBackend: Backend<Error: 'static>, TCompilerError: Error + 'static>(
        &mut self,
        token_id: u32,
    ) -> Result<(), GenerationGatewayError<TBackend, TCompilerError, TTokenConstraint::Error>> {
        self.token_constraint
            .consume_token_id(token_id)
            .map_err(GenerationGatewayError::GeneratedTokenRejectedOnReplay)
    }
}
