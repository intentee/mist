use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::tensor_byte_range::TensorByteRange;
use mist_safetensors_checkpoint_tests::tiny_qwen3_5_embedding_name::tiny_qwen3_5_embedding_name;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn byte_range_reaching_past_the_end_of_its_tensor_is_rejected() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();
    let checkpoint = shard
        .validate_against_tiny_qwen3_5_architecture()
        .unwrap()
        .unwrap();
    let embedding = checkpoint.tensor(&tiny_qwen3_5_embedding_name()).unwrap();
    let tensor_length = embedding.byte_range.length;

    assert!(matches!(
        embedding.read_ranges(&[TensorByteRange {
            offset: 1,
            length: tensor_length
        }]),
        Err(SafetensorsCheckpointError::TensorByteRangeOutsideTensor {
            offset: 1,
            length,
            tensor_length: reported_tensor_length,
            ..
        }) if length == tensor_length && reported_tensor_length == tensor_length
    ));
}
