use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn occupancy_of_a_stopped_engine_is_unavailable() {
    let engine_thread = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_batch_rows()
        .start()
        .unwrap();
    let engine_client = engine_thread.client();
    let answer = engine_client.occupancy().await;

    assert!(
        matches!(answer, Err(EngineClientError::EngineStopped(_)))
            && matches!(
                engine_thread.shutdown(),
                Err(EngineThreadError::InferenceEngineFailed(_))
            )
    );
}
