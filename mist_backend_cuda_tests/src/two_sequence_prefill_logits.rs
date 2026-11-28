use mist_backend_cuda::cuda_backend::CudaBackend;

use crate::prefill_sequence::prefill_sequence;
use crate::step_vectors::step_vectors;
use crate::tiny_cuda_backend_error::TinyCudaBackendError;

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a step the backend cannot run, or of a backend that cannot be closed.
pub fn two_sequence_prefill_logits(
    mut backend: CudaBackend,
) -> Result<Vec<f64>, TinyCudaBackendError> {
    let logits = step_vectors(
        &mut backend,
        vec![
            prefill_sequence(0, vec![0], vec![3, 7, 11, 2, 5]),
            prefill_sequence(2, vec![5], vec![9, 1, 4]),
        ],
    )
    .map_err(TinyCudaBackendError::StepNotRun)?;

    backend
        .close()
        .map_err(TinyCudaBackendError::BackendNotClosed)
        .map(|()| logits.into_iter().flatten().flatten().collect())
}
