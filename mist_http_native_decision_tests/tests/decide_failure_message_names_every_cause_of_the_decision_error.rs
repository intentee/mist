use serde_json::json;

use mist_http_native_decision_tests::tiny_kev_native_decision_router::tiny_kev_native_decision_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn decide_failure_message_names_every_cause_of_the_decision_error() {
    let response = JsonResponse::post(
        tiny_kev_native_decision_router().await.unwrap().router,
        "/v1/decide",
        &json!({"state": "s", "questions": []}),
    )
    .await
    .unwrap();

    assert_eq!(
        response.field("/error/message"),
        Some(json!(
            "the decision failed: the decision request cannot be rendered into decision rows: the decision request is invalid: the decision request has no questions"
        ))
    );
}
