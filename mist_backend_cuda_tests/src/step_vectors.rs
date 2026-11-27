use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;

/// # Errors
///
/// Returns the [`CudaBackendError`] of a step the backend rejects or cannot run.
pub fn step_vectors(
    backend: &mut CudaBackend,
    sequences: Vec<ScheduledSequence>,
) -> Result<Vec<Vec<Vec<f64>>>, CudaBackendError> {
    backend
        .run_step(&BackendStep { sequences })
        .map(|BackendStepOutput { sequences }| {
            sequences
                .into_iter()
                .map(|SequenceReadoutOutput { vectors, .. }| vectors)
                .collect()
        })
}
