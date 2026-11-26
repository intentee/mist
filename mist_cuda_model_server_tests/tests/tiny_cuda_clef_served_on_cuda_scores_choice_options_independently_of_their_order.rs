use serde_json::Value;
use serde_json::json;

use mist_checkpoint_file_paths::checkpoint_file_path::CheckpointFilePath;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_model_server_tests::served_model::ServedModel;
use mist_cuda_model_server_tests::tiny_cuda_clef::tiny_cuda_clef;
use mist_decision_clef_tests::tiny_clef_checkpoint::TinyClefCheckpoint;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_supported_models::supported_model::SupportedModel;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[tokio::test]
async fn tiny_cuda_clef_served_on_cuda_scores_choice_options_independently_of_their_order() {
    let tiny_clef = tiny_cuda_clef();
    let TinyClefCheckpoint {
        backbone_shard,
        head_shard,
    } = TinyClefCheckpoint::write(&tiny_clef).unwrap();
    let served_model = ServedModel::start(
        &SupportedModel::Clef(Box::new(tiny_clef)),
        CheckpointFilePaths {
            files: vec![
                CheckpointFilePath {
                    role: CheckpointFileRole::WeightsShard,
                    path: backbone_shard.path.clone(),
                },
                CheckpointFilePath {
                    role: CheckpointFileRole::DecisionHead,
                    path: head_shard.path.clone(),
                },
                CheckpointFilePath {
                    role: CheckpointFileRole::Tokenizer,
                    path: tiny_byte_level_tokenizer_path(),
                },
            ],
        },
    )
    .await
    .unwrap();
    let option_scores = async |option_keys: [&str; 2]| {
        SocketJsonResponse::post(
            served_model.address,
            "/v1/decide",
            &json!({
                "state": "Two charges on my card!",
                "questions": [{
                    "name": "team",
                    "instructions": "Which team?",
                    "kind": {"choice": {"options": option_keys.map(|key| json!({"key": key, "description": "absent"}))}}
                }]
            }),
        )
        .await
        .unwrap()
        .field("/question_scores/0/option_scores")
        .and_then(|option_scores| option_scores.as_array().cloned())
        .unwrap()
    };
    let in_order = option_scores(["billing", "shipping"]).await;
    let reversed = option_scores(["shipping", "billing"]).await;

    served_model.shut_down().await.unwrap();

    assert_eq!(in_order, reversed.into_iter().rev().collect::<Vec<Value>>());
}
