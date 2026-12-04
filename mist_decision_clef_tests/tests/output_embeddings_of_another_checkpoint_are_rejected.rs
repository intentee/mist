use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef::clef_output_embeddings::ClefOutputEmbeddings;
use mist_decision_clef_tests::tiny_untied_byte_level_architecture::tiny_untied_byte_level_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn output_embeddings_of_another_checkpoint_are_rejected() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();
    let tied_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &tiny_qwen3_5_architecture(),
        &[shard.path],
    )
    .unwrap();

    assert!(matches!(
        ClefOutputEmbeddings::read(&tiny_untied_byte_level_architecture(), &tied_checkpoint),
        Err(ClefError::OutputEmbeddingTensorNotLocated(
            SafetensorsCheckpointError::TensorNotDeclaredConsumed { name }
        )) if name == "lm_head.weight"
    ));
}
