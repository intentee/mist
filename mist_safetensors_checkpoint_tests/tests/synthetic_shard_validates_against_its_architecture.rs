use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn synthetic_shard_validates_against_its_architecture() {
    assert_eq!(
        WrittenShard::write_tiny_hybrid_synthetic_shard()
            .unwrap()
            .validate_against_tiny_hybrid_decoder()
            .unwrap()
            .unwrap()
            .tensors
            .len(),
        55
    );
}
