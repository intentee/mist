use std::num::NonZeroUsize;

use mist_backend_reference::synthetic_reference_transformer::SyntheticReferenceTransformer;
use mist_continuous_batching_engine::generation_failure::GenerationFailure;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[tokio::test]
async fn warmup_generation_that_fails_stops_the_engine() {
    let engine_thread = TinyEngineThreadParts {
        transformer: SyntheticReferenceTransformer::load_tiny_untied_with_non_finite_embedding_row(
            5,
        )
        .unwrap()
        .transformer,
        engine_warmup: EngineWarmup::Generation(greedy_generation_request(
            vec![5],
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
            Err(EngineThreadError::WarmupGenerationFailed {
                failure: GenerationFailure::Sampling(_)
            })
        )
    ));
}
