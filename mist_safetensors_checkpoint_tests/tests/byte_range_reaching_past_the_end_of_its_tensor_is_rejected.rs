use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::tensor_byte_span::TensorByteSpan;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn span_reaching_past_the_end_of_its_tensor_is_rejected() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();
    let checkpoint = shard.validate_against_tiny_qwen3_5_architecture().unwrap();
    let embedding = checkpoint.tensors.first().unwrap();
    let tensor_length = embedding.byte_range.length;

    assert!(matches!(
        embedding.read_spans(&[TensorByteSpan {
            start: 1,
            length: tensor_length
        }]),
        Err(SafetensorsCheckpointError::TensorSpanOutsideTensor {
            start: 1,
            length,
            tensor_length: reported_tensor_length,
            ..
        }) if length == tensor_length && reported_tensor_length == tensor_length
    ));
}
