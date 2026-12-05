use serde_json::json;

use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn tensor_whose_byte_length_exceeds_u64_is_rejected() {
    let header = json!({
        "embed_tokens.weight": {
            "dtype": "BF16",
            "shape": [32, u64::MAX],
            "data_offsets": [0, 8],
        },
    });
    let shard = WrittenShard::write_bytes(
        &SafetensorsShardContents::encode_header_and_data(&header, &[0; 8]).unwrap(),
    )
    .unwrap();
    let tensor_schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema {
            entries: vec![TensorSchemaEntry::new(
                "embed_tokens.weight".to_owned(),
                vec![32, u64::MAX],
                &Bf16Dtype,
            )],
        },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };

    assert!(matches!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&tensor_schemas, &[shard.path]),
        Err(SafetensorsCheckpointError::TensorByteLengthExceedsU64 { name, .. }) if name == "embed_tokens.weight"
    ));
}
