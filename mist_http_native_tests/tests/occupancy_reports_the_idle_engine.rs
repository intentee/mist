use axum::http::StatusCode;
use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn occupancy_reports_the_idle_engine() {
    assert_eq!(
        JsonResponse::get(
            tiny_native_api_router().await.unwrap().router,
            "/v1/occupancy"
        )
        .await
        .unwrap(),
        JsonResponse {
            status: StatusCode::OK,
            body: json!({
                "kv_memory": {
                    "unreserved_kv_pages": 6,
                    "evictable_kv_pages": 0,
                    "unreserved_sequence_slots": 2
                },
                "queued_requests": 0,
                "queued_completion_requests": 0,
                "queued_decision_requests": 0,
                "admitted_generations": 0,
                "admitted_completion_generations": 0,
                "admitted_decision_generations": 0
            }),
        }
    );
}
