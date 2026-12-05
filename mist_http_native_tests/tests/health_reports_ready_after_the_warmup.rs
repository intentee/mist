use axum::http::StatusCode;
use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn health_reports_ready_after_the_warmup() {
    assert_eq!(
        JsonResponse::get(tiny_native_api_router().await.unwrap().router, "/v1/health")
            .await
            .unwrap(),
        JsonResponse {
            status: StatusCode::OK,
            body: json!({"readiness": "ready"}),
        }
    );
}
