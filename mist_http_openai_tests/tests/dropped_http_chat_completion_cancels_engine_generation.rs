use serde_json::json;
use tokio::task;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;

#[tokio::test]
async fn dropped_http_chat_completion_cancels_engine_generation() {
    let RouterAndEngineThread {
        router,
        engine_thread,
    } = scripted_byte_level_openai_api_router(vec![u32::from(b'a'); 128])
        .await
        .unwrap();
    let engine_client = engine_thread.client();
    let status = EventStreamResponse::start_and_drop(
        router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 128,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(status.as_u16(), 200);

    task::yield_now().await;

    let occupancy = engine_client.occupancy().await.unwrap();

    assert_eq!(
        [occupancy.admitted_generations, occupancy.queued_requests],
        [0, 0]
    );
    engine_thread.shutdown().unwrap();
}
