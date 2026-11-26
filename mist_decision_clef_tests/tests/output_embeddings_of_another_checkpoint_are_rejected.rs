use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef::clef_output_embeddings::ClefOutputEmbeddings;
use mist_decision_clef_tests::tiny_untied_byte_level_architecture::tiny_untied_byte_level_architecture;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn output_embeddings_of_another_checkpoint_are_rejected() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();

    assert!(matches!(
        ClefOutputEmbeddings::read(&tiny_untied_byte_level_architecture(), &[shard.path]),
        Err(ClefError::OutputEmbeddingsNotLoadable(_))
    ));
}
