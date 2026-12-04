use mist_backend::backend_profile::BackendProfile;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::prefill_sequence::prefill_sequence;
use crate::tiny_recurrent_state_pages::tiny_recurrent_state_pages;

/// # Errors
///
/// Returns [`CudaBackendTestsError::RecurrentStatePageExceedsU32`] when a page of a sequence slot does not fit 32 bits.
pub fn tiny_prefill_sequences(
    profile: &BackendProfile,
    token_ids_of_sequences: Vec<Vec<u32>>,
    readout: fn(&[u32]) -> SequenceReadout,
) -> Result<Vec<ScheduledSequence>, CudaBackendTestsError> {
    token_ids_of_sequences
        .into_iter()
        .zip(0_u32..)
        .map(|(token_ids, sequence_slot)| {
            tiny_recurrent_state_pages(profile, sequence_slot).map(|recurrent_state_pages| {
                ScheduledSequence {
                    readout: readout(&token_ids),
                    ..prefill_sequence(
                        sequence_slot,
                        vec![sequence_slot],
                        recurrent_state_pages,
                        token_ids,
                    )
                }
            })
        })
        .collect()
}

#[must_use]
pub fn final_hidden_state_of_every_token(token_ids: &[u32]) -> SequenceReadout {
    SequenceReadout::FinalHiddenStates {
        new_token_offsets: (0_u32..).take(token_ids.len()).collect(),
    }
}

#[must_use]
pub const fn no_readout(_token_ids: &[u32]) -> SequenceReadout {
    SequenceReadout::Nothing
}
