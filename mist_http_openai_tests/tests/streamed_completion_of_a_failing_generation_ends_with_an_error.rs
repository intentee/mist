use serde_json::json;

use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router_for;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;

#[tokio::test]
async fn streamed_completion_of_a_failing_generation_ends_with_an_error() {
    let router_and_engine_thread = tiny_openai_api_router_for(
        TinyEngineThreadParts {
            transformer:
                Qwen3_5ReferenceModel::load_tiny_untied_synthetic_shard_with_non_finite_embedding_row(
                    5,
                )
                .unwrap()
                .transformer,
            ..TinyEngineThreadParts::load().unwrap()
        }
        .start()
        .unwrap(),
    )
    .await
    .unwrap();
    let response = EventStreamResponse::post(
        router_and_engine_thread.router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [5],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(0, "/error/code"),
            response.json_field(0, "/error/type"),
            Some(json!(response.data.len())),
        ],
        [
            Some(json!("generation_failed")),
            Some(json!("server_error")),
            Some(json!(1)),
        ]
    );
}
