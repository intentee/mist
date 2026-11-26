use std::num::NonZeroUsize;

use mist_engine_driver_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;
use mist_inference_engine::generation_outcome::GenerationOutcome;

#[tokio::test]
async fn shutdown_finishes_generations_in_flight() {
    let driver = tiny_engine_driver().unwrap();
    let generation_receiver = driver
        .client()
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(5).unwrap(),
        ))
        .await
        .unwrap();

    driver.shutdown().unwrap();

    assert!(matches!(
        generation_receiver.outcome.await,
        Ok(GenerationOutcome::Finished { .. })
    ));
}
