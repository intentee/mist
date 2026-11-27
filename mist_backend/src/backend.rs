use std::error::Error;
use std::fmt::Debug;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

use crate::backend_profile::BackendProfile;
use crate::backend_step::BackendStep;
use crate::backend_step_output::BackendStepOutput;

pub trait Backend: Debug {
    type Error: Error;

    fn embedding_row_count(&self) -> u32;

    fn profile(&self) -> BackendProfile;

    /// # Errors
    ///
    /// Returns the backend's error when the step cannot be executed.
    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error>;

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet>;
}
