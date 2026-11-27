use std::num::NonZeroUsize;

use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_engine_driver_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_inference_engine::generation_failure::GenerationFailure;
use mist_reference_model_qwen3_5::qwen3_5_reference_model::Qwen3_5ReferenceModel;

#[tokio::test]
async fn warmup_generation_that_fails_stops_the_engine() {
    let driver = TinyEngineDriverParts {
        transformer:
            Qwen3_5ReferenceModel::load_tiny_untied_synthetic_shard_with_non_finite_embedding_row(5)
                .unwrap()
                .transformer,
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            vec![5],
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
            Err(EngineDriverError::WarmupGenerationFailed {
                failure: GenerationFailure::Sampling(_)
            })
        )
    ));
}
