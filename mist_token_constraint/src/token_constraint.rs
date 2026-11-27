use std::error::Error;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

use crate::grammar_capture::GrammarCapture;

pub trait TokenConstraint {
    type Error: Error;

    fn captures_after(&self, captured_count: usize) -> Vec<GrammarCapture>;

    /// # Errors
    ///
    /// Returns the constraint's error when it cannot decide which tokens may follow.
    fn compute_allowed_token_ids(&mut self) -> Result<AllowedTokenIdSet, Self::Error>;

    /// # Errors
    ///
    /// Returns the constraint's error when the token cannot continue the constrained output.
    fn consume_token_id(&mut self, token_id: u32) -> Result<(), Self::Error>;

    #[must_use]
    fn independent_copy(&self) -> Self
    where
        Self: Sized;
}
