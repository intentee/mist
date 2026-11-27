use std::num::NonZeroUsize;

use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_engine_driver_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[tokio::test]
async fn driver_awaited_until_ready_returns_its_warmup_failure() {
    let driver = TinyEngineDriverParts {
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            Vec::new(),
            NonZeroUsize::MIN,
        )),
        ..TinyEngineDriverParts::load().unwrap()
    }
    .start()
    .unwrap();

    assert!(matches!(
        driver.until_ready().await,
        Err(EngineDriverError::InferenceEngineFailed(
            InferenceEngineError::EmptyPrompt
        ))
    ));
}
