use serde_json::json;

use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router_for;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn generation_with_non_finite_logits_fails() {
    let router_and_engine_thread = tiny_native_api_router_for(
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
    let response = JsonResponse::post(
        router_and_engine_thread.router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [5],
            "max_generated_token_count": 2,
            "stop_token_ids": [],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/kind")
        ],
        [Some(json!(500)), Some(json!("generation_failed"))]
    );
}
