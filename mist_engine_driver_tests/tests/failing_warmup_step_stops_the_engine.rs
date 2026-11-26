use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[test]
fn failing_warmup_step_stops_the_engine() {
    assert!(matches!(
        TinyEngineDriverParts::load()
            .unwrap()
            .without_backend_state_slots()
            .start()
            .unwrap()
            .shutdown(),
        Err(EngineDriverError::InferenceEngineFailed(
            InferenceEngineError::BackendStepFailed(_)
        ))
    ));
}
