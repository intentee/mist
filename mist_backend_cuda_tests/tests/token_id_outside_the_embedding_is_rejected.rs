use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn token_id_outside_the_embedding_is_rejected() {
    assert!(matches!(
        step_vectors(
            &mut tiny_cuda_backend(
                &tiny_cuda_qwen3_5_architecture(),
                8,
                3,
                CudaLogitReadout::Served
            )
            .unwrap(),
            vec![prefill_sequence(0, vec![0], vec![3, 32])],
        ),
        Err(CudaBackendError::TokenIdOutsideEmbedding {
            token_id: 32,
            embedding_row_count: 32
        })
    ));
}
