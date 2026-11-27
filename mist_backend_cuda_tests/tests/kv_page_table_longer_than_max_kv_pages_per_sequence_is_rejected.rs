use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn kv_page_table_longer_than_max_kv_pages_per_sequence_is_rejected() {
    assert!(matches!(
        step_vectors(
            &mut tiny_cuda_backend(
                &tiny_cuda_qwen3_5_architecture(),
                8,
                3,
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates
            )
            .unwrap(),
            vec![prefill_sequence(0, vec![0, 1, 2], vec![3])],
        ),
        Err(
            CudaBackendError::KvPageTableLongerThanMaxKvPagesPerSequence {
                state_slot: 0,
                kv_page_table_length: 3,
                max_kv_pages_per_sequence: 2
            }
        )
    ));
}
