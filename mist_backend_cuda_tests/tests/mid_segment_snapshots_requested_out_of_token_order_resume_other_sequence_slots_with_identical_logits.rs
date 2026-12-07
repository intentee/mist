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
fn mid_segment_snapshots_requested_out_of_token_order_resume_other_sequence_slots_with_identical_logits()
 {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let mut backend = tiny_cuda_backend(
        &architecture,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let token_ids: Vec<u32> = (0..24).map(|index| (index * 7 + 3) % 32).collect();
    let saved = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            recurrent_state_snapshot_saves: vec![
                RecurrentStateSnapshotSave {
                    token_count: 16,
                    snapshot_kv_pages: vec![5],
                },
                RecurrentStateSnapshotSave {
                    token_count: 8,
                    snapshot_kv_pages: vec![4],
                },
            ],
            ..prefill_sequence(
                0,
                vec![0],
                tiny_recurrent_state_pages(&profile, 0).unwrap(),
                token_ids.clone(),
            )
        }],
    )
    .unwrap()
    .concat();
    let mut resumed_from = |sequence_slot: u32, token_count: u32, snapshot_kv_page: u32| {
        step_vectors(
            &mut backend,
            vec![ScheduledSequence {
                first_new_token_position: token_count,
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: vec![snapshot_kv_page],
                },
                ..prefill_sequence(
                    sequence_slot,
                    vec![0],
                    tiny_recurrent_state_pages(&profile, sequence_slot).unwrap(),
                    token_ids.get(token_count as usize..).unwrap().to_vec(),
                )
            }],
        )
        .unwrap()
        .concat()
    };

    assert_eq!(
        [resumed_from(1, 8, 4), resumed_from(2, 16, 5)],
        [
            saved.get(8..).unwrap().to_vec(),
            saved.get(16..).unwrap().to_vec()
        ]
    );
}
