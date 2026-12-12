/// Where each readout row produced by a sub-round belongs in the step's output vectors.
#[derive(Clone, Copy, Debug)]
pub struct ReadoutDestination {
    pub step_sequence_index: usize,
    pub return_full_logits: bool,
}
