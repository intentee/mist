use mist_backend_cuda_tests::logits_outside_their_rounding_bound::logits_outside_their_rounding_bound;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;

#[test]
fn untied_logits_project_final_hidden_states_onto_the_lm_head_rows() {
    assert_eq!(
        logits_outside_their_rounding_bound(&Qwen3_5Architecture {
            tied_embeddings: false,
            ..tiny_cuda_qwen3_5_architecture()
        })
        .unwrap(),
        Vec::<usize>::new()
    );
}
