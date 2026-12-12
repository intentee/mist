use std::error::Error;
use std::fmt::Debug;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

use crate::backend_profile::BackendProfile;
use crate::backend_step::BackendStep;
use crate::backend_step_output::BackendStepOutput;

pub trait Backend: Debug {
    type Error: Error;
    type PendingStep;

    /// Completes a step previously enqueued via [`Self::enqueue_step`], blocking only until its outputs are ready.
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the enqueued step fails or its outputs cannot be decoded.
    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error>;

    fn embedding_row_count(&self) -> u32;

    /// Enqueues a step for execution, returning a handle to be completed via [`Self::complete_step`].
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the step cannot be validated or launched.
    fn enqueue_step(&mut self, step: &BackendStep) -> Result<Self::PendingStep, Self::Error>;

    fn profile(&self) -> BackendProfile;

    /// # Errors
    ///
    /// Returns the backend's error when the step cannot be executed.
    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        self.enqueue_step(step)
            .and_then(|pending_step| self.complete_step(pending_step))
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet>;
}
