use std::num::NonZeroUsize;

use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn submission_after_shutdown_is_rejected() {
    let engine_thread = tiny_engine_thread().unwrap();
    let engine_client = engine_thread.client();

    engine_thread.shutdown().unwrap();

    assert!(matches!(
        engine_client
            .submit_generation(greedy_generation_request(vec![1], NonZeroUsize::MIN))
            .await,
        Err(EngineClientError::EngineStopped(_))
    ));
}
