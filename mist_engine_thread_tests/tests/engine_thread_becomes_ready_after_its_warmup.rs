use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn engine_thread_becomes_ready_after_its_warmup() {
    let engine_thread = tiny_engine_thread().unwrap();
    let mut engine_client = engine_thread.client();

    engine_client.until_ready().await;

    assert_eq!(engine_client.readiness(), EngineReadiness::Ready);
}
