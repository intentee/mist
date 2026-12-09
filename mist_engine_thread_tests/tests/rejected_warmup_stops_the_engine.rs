use std::num::NonZeroUsize;

use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn rejected_warmup_stops_the_engine() {
    let engine_thread = TinyEngineThreadParts {
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            Vec::new(),
            NonZeroUsize::MIN,
        )),
        ..TinyEngineThreadParts::load().unwrap()
    }
    .start()
    .unwrap();
    let readiness = engine_thread.client().until_ready().await;

    assert!(matches!(
        (readiness, engine_thread.shutdown()),
        (
            EngineReadiness::Stopped,
            Err(EngineThreadError::InferenceEngineFailed(
                InferenceEngineError::EmptyPrompt
            ))
        )
    ));
}
