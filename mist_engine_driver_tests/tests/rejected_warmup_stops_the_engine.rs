use std::num::NonZeroUsize;

use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_engine_driver_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[tokio::test]
async fn rejected_warmup_stops_the_engine() {
    let driver = TinyEngineDriverParts {
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            Vec::new(),
            NonZeroUsize::MIN,
        )),
        ..TinyEngineDriverParts::load().unwrap()
    }
    .start()
    .unwrap();
    let readiness = driver.client().until_ready().await;

    assert!(matches!(
        (readiness, driver.shutdown()),
        (
            EngineReadiness::Stopped,
            Err(EngineDriverError::InferenceEngineFailed(
                InferenceEngineError::EmptyPrompt
            ))
        )
    ));
}
