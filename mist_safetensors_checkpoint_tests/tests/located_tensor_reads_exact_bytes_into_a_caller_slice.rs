use std::fs::OpenOptions;
use std::slice;

use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::explicit_tensor::ExplicitTensor;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn located_tensor_reads_exact_bytes_into_a_caller_slice() {
    let values = [1.5_f32, -2.25_f32];
    let schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema {
            entries: vec![TensorSchemaEntry::new(
                "weight".to_owned(),
                vec![2],
                &Bf16Dtype,
            )],
        },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };
    let shard = WrittenShard::write_explicit(
        &schemas,
        &[ExplicitTensor {
            name: "weight".to_owned(),
            values: values.to_vec(),
        }],
    )
    .unwrap();
    let shard_path = shard.path;
    let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &schemas,
        slice::from_ref(&shard_path),
    )
    .unwrap();
    let tensor = checkpoint.tensor("weight").unwrap();
    let expected_bytes = tensor.read_bytes().unwrap();
    let mut destination = vec![0_u8; expected_bytes.len()];

    tensor.read_exact_into(&mut destination).unwrap();
    assert_eq!(destination, expected_bytes);

    let mut wrong_size = vec![0_u8; 2];
    assert!(matches!(
        tensor.read_exact_into(&mut wrong_size),
        Err(SafetensorsCheckpointError::TensorByteRangeOutsideTensor {
            offset: 0,
            length: 2,
            tensor_length: 4,
            ..
        })
    ));

    OpenOptions::new()
        .write(true)
        .open(&shard_path)
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(matches!(
        tensor.read_exact_into(&mut destination),
        Err(SafetensorsCheckpointError::TensorUnreadable { .. })
    ));
}
