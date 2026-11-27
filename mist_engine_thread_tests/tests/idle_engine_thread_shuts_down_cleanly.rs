use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn idle_engine_thread_shuts_down_cleanly() {
    let engine_thread = tiny_engine_thread().unwrap();

    engine_thread.client().until_ready().await;

    assert!(matches!(engine_thread.shutdown(), Ok(_backend)));
}
