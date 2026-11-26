use std::any::Any;
use std::io;

use thiserror::Error;

use mist_backend::backend::Backend;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[derive(Debug, Error)]
pub enum EngineDriverError<TBackend: Backend<Error: 'static>> {
    #[error("the engine failed and stopped")]
    InferenceEngineFailed(#[source] InferenceEngineError<TBackend::Error>),
    #[error("the engine thread panicked")]
    ThreadPanicked(Box<dyn Any + Send>),
    #[error("the engine thread cannot be spawned")]
    ThreadNotSpawnable(#[source] io::Error),
}
