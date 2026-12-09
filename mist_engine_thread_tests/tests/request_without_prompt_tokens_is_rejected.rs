use std::num::NonZeroUsize;

use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn request_without_prompt_tokens_is_rejected() {
    assert!(matches!(
        tiny_engine_thread()
            .unwrap()
            .client()
            .submit_generation(greedy_generation_request(Vec::new(), NonZeroUsize::MIN))
            .await,
        Err(EngineClientError::SubmissionRejected(
            InferenceEngineError::EmptyPrompt
        ))
    ));
}
