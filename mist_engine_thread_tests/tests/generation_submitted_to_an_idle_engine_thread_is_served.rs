use std::num::NonZeroUsize;

use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn generation_submitted_to_an_idle_engine_thread_is_served() {
    let engine_thread = tiny_engine_thread().unwrap();
    let mut engine_client = engine_thread.client();

    engine_client.until_ready().await;

    let generation_receiver = engine_client
        .submit_generation(greedy_generation_request(vec![1], NonZeroUsize::MIN))
        .await
        .unwrap();

    assert!(matches!(
        generation_receiver.outcome.await,
        Ok(GenerationOutcome::Finished { .. })
    ));
}
