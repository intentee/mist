use axum::http::StatusCode;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;
use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;

#[tokio::test]
async fn capacity_reports_the_capacity_plan() {
    assert_eq!(
        JsonResponse::get(
            tiny_native_api_router().await.unwrap().router,
            "/v1/capacity"
        )
        .await
        .unwrap(),
        JsonResponse {
            status: StatusCode::OK,
            body: serde_json::to_value(tiny_capacity_plan()).unwrap(),
        }
    );
}
