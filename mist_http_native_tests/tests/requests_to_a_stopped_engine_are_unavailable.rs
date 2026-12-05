use serde_json::json;

use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router_for;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn requests_to_a_stopped_engine_are_unavailable() {
    let router_and_engine_thread = tiny_native_api_router_for(
        TinyEngineThreadParts::load()
            .unwrap()
            .without_backend_batch_rows()
            .start()
            .unwrap(),
    )
    .await
    .unwrap();
    let generation = JsonResponse::post(
        router_and_engine_thread.router.clone(),
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 1,
            "stop_token_ids": [],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await
    .unwrap();
    let occupancy = JsonResponse::get(router_and_engine_thread.router.clone(), "/v1/occupancy")
        .await
        .unwrap();
    let health = JsonResponse::get(router_and_engine_thread.router, "/v1/health")
        .await
        .unwrap();
    let engine_failure_observed = matches!(
        router_and_engine_thread.engine_thread.shutdown(),
        Err(EngineThreadError::InferenceEngineFailed(_))
    );

    assert_eq!(
        [
            generation.field("/error/kind"),
            occupancy.field("/error/kind"),
            Some(json!(health.status.as_u16())),
            health.field("/readiness"),
            Some(json!(engine_failure_observed)),
        ],
        [
            Some(json!("engine_stopped_before_submission")),
            Some(json!("occupancy_not_reported")),
            Some(json!(503)),
            Some(json!("stopped")),
            Some(json!(true))
        ]
    );
}
