use mist_cuda_catalogued_model_http_server_tests::served_model::ServedModel;
use mist_cuda_catalogued_model_http_server_tests::tiny_cuda_clef::tiny_cuda_clef;
use mist_decision_clef_tests::tiny_clef_checkpoint::TinyClefCheckpoint;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_resolved_checkpoint_files::checkpoint_file_path::CheckpointFilePath;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[tokio::test]
async fn tiny_cuda_clef_is_served_again_after_its_shutdown() {
    let tiny_clef = tiny_cuda_clef();
    let TinyClefCheckpoint {
        backbone_shard,
        head_shard,
    } = TinyClefCheckpoint::write(&tiny_clef).unwrap();
    let supported_model = SupportedModel::Clef(Box::new(tiny_clef));
    let checkpoint_file_paths = CheckpointFilePaths {
        files: vec![
            CheckpointFilePath {
                role: CheckpointFileRole::WeightsShard,
                path: backbone_shard.path.clone(),
            },
            CheckpointFilePath {
                role: CheckpointFileRole::DecisionHead,
                path: head_shard.path.clone(),
            },
        ],
    };

    ServedModel::start(
        &supported_model,
        checkpoint_file_paths.clone(),
        OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap(),
    )
    .await
    .unwrap()
    .shut_down()
    .await
    .unwrap();

    assert!(matches!(
        ServedModel::start(
            &supported_model,
            checkpoint_file_paths,
            OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap(),
        )
        .await
        .unwrap()
        .shut_down()
        .await,
        Ok(())
    ));
}
