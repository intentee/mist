use serde_json::json;

use mist_http_native_decision_tests::tiny_kev_native_decision_router::tiny_kev_native_decision_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn decide_failure_reports_the_kind_of_the_decision_error() {
    let response = JsonResponse::post(
        tiny_kev_native_decision_router().await.unwrap().router,
        "/v1/decide",
        &json!({"state": "s", "questions": []}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/kind")
        ],
        [Some(json!(400)), Some(json!("decision_not_renderable"))]
    );
}
