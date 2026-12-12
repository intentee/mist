use crate::readout_target::ReadoutTarget;

/// Where each readout row produced by a sub-round belongs in the step's output vectors.
#[derive(Clone, Debug)]
pub struct ReadoutDestination {
    pub step_sequence_index: usize,
    pub target: ReadoutTarget,
}
