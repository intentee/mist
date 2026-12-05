use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::tiny_qwen3_5_embedding_name::tiny_qwen3_5_embedding_name;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn located_tensor_bytes_match_the_written_data() {
    let contents = tiny_architecture_shard_contents().unwrap();
    let shard = WrittenShard::write(&contents).unwrap();
    let checkpoint = shard
        .validate_against_tiny_qwen3_5_architecture()
        .unwrap()
        .unwrap();
    let embedding = checkpoint.tensor(&tiny_qwen3_5_embedding_name()).unwrap();
    let SafetensorsTensorEntry {
        data_offsets: [begin, end],
        ..
    } = serde_json::from_value(
        contents
            .header
            .get(&embedding.schema_entry.name)
            .unwrap()
            .clone(),
    )
    .unwrap();

    assert_eq!(
        embedding.read_bytes().unwrap(),
        contents
            .data
            .get(usize::try_from(begin).unwrap()..usize::try_from(end).unwrap())
            .unwrap()
    );
}
