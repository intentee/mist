use serde_json::json;

use mist_http_native_decision_tests::tiny_kev_native_decision_router::tiny_kev_native_decision_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn decision_node_reports_its_readiness() {
    let response = JsonResponse::get(
        tiny_kev_native_decision_router().await.unwrap().router,
        "/v1/health",
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/readiness")
        ],
        [Some(json!(200)), Some(json!("ready"))]
    );
}
