use mist_backend::sequence_readout_output::SequenceReadoutOutput;

use crate::pending_final_round_readout::PendingFinalRoundReadout;

/// In-flight GPU step returned by [`crate::qwen4_cuda_backend::Qwen4CudaBackend`]'s `enqueue_step`.
pub struct PendingQwen4Step {
    pub(crate) outputs: Vec<SequenceReadoutOutput>,
    pub(crate) final_readout: Option<PendingFinalRoundReadout>,
}
