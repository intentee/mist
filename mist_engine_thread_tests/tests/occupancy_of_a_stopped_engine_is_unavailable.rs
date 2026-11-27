use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn occupancy_of_a_stopped_engine_is_unavailable() {
    let engine_client = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_state_slots()
        .start()
        .unwrap()
        .client();

    assert!(matches!(
        engine_client.occupancy().await,
        Err(EngineClientError::EngineStopped(_))
    ));
}
