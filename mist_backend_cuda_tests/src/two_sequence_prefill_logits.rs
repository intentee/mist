use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::prefill_sequence::prefill_sequence;
use crate::step_vectors::step_vectors;
use crate::tiny_recurrent_state_pages::tiny_recurrent_state_pages;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a step the backend cannot run, or of a backend that cannot be closed.
pub fn two_sequence_prefill_logits(
    mut backend: CudaBackend,
) -> Result<Vec<f64>, CudaBackendTestsError> {
    let profile = backend.profile();
    let logits = step_vectors(
        &mut backend,
        vec![
            prefill_sequence(
                0,
                vec![0],
                tiny_recurrent_state_pages(&profile, 0)?,
                vec![3, 7, 11, 2, 5],
            ),
            prefill_sequence(
                2,
                vec![5],
                tiny_recurrent_state_pages(&profile, 2)?,
                vec![9, 1, 4],
            ),
        ],
    )
    .map_err(CudaBackendTestsError::StepNotRun)?;

    backend
        .close()
        .map_err(CudaBackendTestsError::BackendNotClosed)
        .map(|()| logits.into_iter().flatten().flatten().collect())
}
