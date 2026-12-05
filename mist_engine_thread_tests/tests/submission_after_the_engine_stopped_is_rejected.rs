use std::num::NonZeroUsize;

use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn submission_after_the_engine_stopped_is_rejected() {
    let engine_thread = TinyEngineThreadParts::load()
        .unwrap()
        .without_backend_batch_rows()
        .start()
        .unwrap();
    let engine_client = engine_thread.client();
    let answer = engine_client
        .submit_generation(greedy_generation_request(vec![1], NonZeroUsize::MIN))
        .await;

    assert!(
        matches!(answer, Err(EngineClientError::EngineStopped(_)))
            && matches!(
                engine_thread.shutdown(),
                Err(EngineThreadError::InferenceEngineFailed(_))
            )
    );
}
