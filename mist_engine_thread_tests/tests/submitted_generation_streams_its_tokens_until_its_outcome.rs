use std::num::NonZeroUsize;

use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn submitted_generation_streams_its_tokens_until_its_outcome() {
    let engine_thread = tiny_engine_thread().unwrap();
    let engine_client = engine_thread.client();
    let mut generation_receiver = engine_client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(2).unwrap(),
        ))
        .await
        .unwrap();
    let mut generated_token_count = 0;

    while generation_receiver.output_tokens.recv().await.is_some() {
        generated_token_count += 1;
    }

    assert!(matches!(
        (generated_token_count, generation_receiver.outcome.await),
        (
            2,
            Ok(GenerationOutcome::Finished {
                ending: GenerationEnding::MaxGeneratedTokenCountReached
            })
        )
    ));
}
