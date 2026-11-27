use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[test]
fn failing_warmup_step_stops_the_engine() {
    assert!(matches!(
        TinyEngineThreadParts::load()
            .unwrap()
            .without_backend_state_slots()
            .start()
            .unwrap()
            .shutdown(),
        Err(EngineThreadError::InferenceEngineFailed(
            InferenceEngineError::BackendStepFailed(_)
        ))
    ));
}
