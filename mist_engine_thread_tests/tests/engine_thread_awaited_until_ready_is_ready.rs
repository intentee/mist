use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn engine_thread_awaited_until_ready_is_ready() {
    let engine_thread = tiny_engine_thread().unwrap().until_ready().await;

    assert!(matches!(
        engine_thread.map(|engine_thread| engine_thread.client().readiness()),
        Ok(EngineReadiness::Ready)
    ));
}
