use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_safetensors_checkpoint::tensor_byte_range::TensorByteRange;
use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::tiny_qwen3_5_embedding_name::tiny_qwen3_5_embedding_name;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn located_tensor_byte_ranges_read_their_bytes_in_the_order_given() {
    let contents = tiny_architecture_shard_contents().unwrap();
    let shard = WrittenShard::write(&contents).unwrap();
    let checkpoint = shard
        .validate_against_tiny_qwen3_5_architecture()
        .unwrap()
        .unwrap();
    let embedding = checkpoint.tensor(&tiny_qwen3_5_embedding_name()).unwrap();
    let SafetensorsTensorEntry {
        data_offsets: [begin, _],
        ..
    } = serde_json::from_value(
        contents
            .header
            .get(&embedding.schema_entry.name)
            .unwrap()
            .clone(),
    )
    .unwrap();
    let data_byte = |offset: u64| {
        *contents
            .data
            .get(usize::try_from(begin + offset).unwrap())
            .unwrap()
    };

    assert_eq!(
        embedding
            .read_ranges(&[
                TensorByteRange {
                    offset: 6,
                    length: 2
                },
                TensorByteRange {
                    offset: 1,
                    length: 3
                },
            ])
            .unwrap(),
        [6, 7, 1, 2, 3].map(data_byte)
    );
}
