use std::num::NonZeroUsize;

use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn engine_thread_awaited_until_ready_returns_its_warmup_failure() {
    let engine_thread = TinyEngineThreadParts {
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            Vec::new(),
            NonZeroUsize::MIN,
        )),
        ..TinyEngineThreadParts::load().unwrap()
    }
    .start()
    .unwrap();

    assert!(matches!(
        engine_thread.until_ready().await,
        Err(EngineThreadError::InferenceEngineFailed(
            InferenceEngineError::EmptyPrompt
        ))
    ));
}
