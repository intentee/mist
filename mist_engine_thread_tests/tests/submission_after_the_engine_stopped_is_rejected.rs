use std::num::NonZeroUsize;

use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn submission_after_the_engine_stopped_is_rejected() {
    let engine_client = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_state_slots()
        .start()
        .unwrap()
        .client();

    assert!(matches!(
        engine_client
            .submit_generation(greedy_generation_request(vec![1], NonZeroUsize::MIN))
            .await,
        Err(EngineClientError::EngineStopped(_))
    ));
}
