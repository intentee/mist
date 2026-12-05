use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn synthetic_shard_validates_against_its_architecture() {
    assert_eq!(
        WrittenShard::write_tiny_qwen3_5_synthetic_shard()
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap()
            .unwrap()
            .tensors
            .len(),
        55
    );
}
