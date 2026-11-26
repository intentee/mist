use serde_json::json;

use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64::tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

#[test]
fn tensor_whose_byte_length_exceeds_u64_is_rejected() {
    let header = json!({
        "model.language_model.embed_tokens.weight": {
            "dtype": "BF16",
            "shape": [32, u64::MAX],
            "data_offsets": [0, 8],
        },
    });
    let shard = WrittenShard::write_bytes(
        &SafetensorsShardContents::encode_header_and_data(&header, &[0; 8]).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64(),
            &[shard.path]
        ),
        Err(SafetensorsCheckpointError::TensorByteLengthExceedsU64 { name, .. }) if name == "model.language_model.embed_tokens.weight"
    ));
}
