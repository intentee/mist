use mist_backend_cuda_tests::logits_outside_their_rounding_bound::logits_outside_their_rounding_bound;
use mist_backend_cuda_tests::tiny_cuda_qwen3_architecture::tiny_cuda_qwen3_architecture;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_checkpoint_weight_dtypes::Qwen3CheckpointWeightDtypes;

#[test]
fn tied_f32_logits_project_final_hidden_states_onto_the_f32_embedding_rows() {
    let architecture = tiny_cuda_qwen3_architecture();

    assert_eq!(
        logits_outside_their_rounding_bound(&Qwen3Architecture {
            checkpoint_weight_dtypes: Qwen3CheckpointWeightDtypes {
                embedding: DenseFloatDtype::F32,
                ..architecture.checkpoint_weight_dtypes
            },
            ..architecture
        })
        .unwrap(),
        Vec::<usize>::new()
    );
}
