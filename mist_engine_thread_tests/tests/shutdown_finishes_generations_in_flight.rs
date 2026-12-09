use std::num::NonZeroUsize;

use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn shutdown_finishes_generations_in_flight() {
    let engine_thread = tiny_engine_thread().unwrap();
    let generation_receiver = engine_thread
        .client()
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(5).unwrap(),
        ))
        .await
        .unwrap();

    engine_thread.shutdown().unwrap();

    assert!(matches!(
        generation_receiver.outcome.await,
        Ok(GenerationOutcome::Finished { .. })
    ));
}
