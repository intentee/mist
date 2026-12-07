use mist_backend::backend::Backend;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn snapshot_saved_mid_segment_at_a_chunk_boundary_resumes_another_sequence_slot_with_identical_logits()
 {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let mut backend = tiny_cuda_backend(
        &architecture,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let snapshot_kv_pages: Vec<u32> = (4..)
        .take(usize::try_from(profile.kv_pages_per_recurrent_state).unwrap())
        .collect();
    let saved = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                token_count: 16,
                snapshot_kv_pages: snapshot_kv_pages.clone(),
            }],
            ..prefill_sequence(
                0,
                vec![0],
                tiny_recurrent_state_pages(&profile, 0).unwrap(),
                vec![
                    3, 7, 11, 2, 5, 13, 17, 19, 8, 14, 20, 26, 9, 15, 21, 27, 23, 29, 31, 1, 6,
                ],
            )
        }],
    )
    .unwrap();
    let resumed = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            first_new_token_position: 16,
            recurrent_state_source: RecurrentStateSource::Snapshot { snapshot_kv_pages },
            ..prefill_sequence(
                1,
                vec![0],
                tiny_recurrent_state_pages(&profile, 1).unwrap(),
                vec![23, 29, 31, 1, 6],
            )
        }],
    )
    .unwrap();

    assert_eq!(resumed.concat(), saved.concat().split_off(16));
}
