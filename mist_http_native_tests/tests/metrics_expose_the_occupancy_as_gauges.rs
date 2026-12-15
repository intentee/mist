use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn metrics_expose_the_occupancy_as_gauges() {
    assert_eq!(
        JsonResponse::text(
            tiny_native_api_router().await.unwrap().router,
            "/v1/metrics"
        )
        .await
        .unwrap(),
        "# TYPE mist_unreserved_kv_pages gauge\nmist_unreserved_kv_pages 6\n\
         # TYPE mist_evictable_kv_pages gauge\nmist_evictable_kv_pages 0\n\
         # TYPE mist_unreserved_sequence_slots gauge\nmist_unreserved_sequence_slots 2\n\
         # TYPE mist_queued_requests gauge\nmist_queued_requests 0\n\
         # TYPE mist_queued_completion_requests gauge\nmist_queued_completion_requests 0\n\
         # TYPE mist_queued_decision_requests gauge\nmist_queued_decision_requests 0\n\
         # TYPE mist_admitted_generations gauge\nmist_admitted_generations 0\n\
         # TYPE mist_admitted_completion_generations gauge\nmist_admitted_completion_generations 0\n\
         # TYPE mist_admitted_decision_generations gauge\nmist_admitted_decision_generations 0\n"
    );
}
