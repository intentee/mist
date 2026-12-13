use mist_backend::sequence_readout_shape::SequenceReadoutShape;

use crate::step_participation::StepParticipation;

/// In-flight step handle returned by [`crate::inference_engine::InferenceEngine::begin_step`].
pub struct PendingEngineStep<TPendingBackendStep> {
    pub(crate) pending_backend_step: TPendingBackendStep,
    pub(crate) scheduled_commits: Vec<StepParticipation>,
    pub(crate) requested_readout_shapes: Vec<SequenceReadoutShape>,
    pub(crate) is_deferred_verify_step: bool,
}
