use mist_backend_cuda_tests::logits_outside_their_rounding_bound::logits_outside_their_rounding_bound;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;

#[test]
fn tied_logits_project_final_hidden_states_onto_the_embedding_rows() {
    assert_eq!(
        logits_outside_their_rounding_bound(&tiny_cuda_qwen3_5_architecture()).unwrap(),
        Vec::<usize>::new()
    );
}
