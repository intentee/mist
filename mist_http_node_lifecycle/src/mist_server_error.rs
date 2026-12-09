use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum MistServerError<TBackend: Backend<Error: 'static>, TTokenConstraintError> {
    #[error("the capacity plan cannot be serialized for the status API")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the engine thread ended with a failure")]
    EngineThreadEndedWithFailure(#[source] EngineThreadError<TBackend, TTokenConstraintError>),
    #[error("the task that shuts the engine down cannot be joined")]
    EngineThreadShutdownTaskNotJoined(#[source] JoinError),
    #[error("the HTTP server failed while serving")]
    HttpServingFailed(#[source] io::Error),
    #[error(
        "the server could not serve ({serving_failure}), and its engine thread ended with a failure or the task that shuts it down could not be joined"
    )]
    ServingAndEngineThreadFailed {
        serving_failure: Box<Self>,
        #[source]
        engine_thread_failure: Box<Self>,
    },
    #[error("that the server serves cannot be announced")]
    ServingNotAnnounced(#[source] io::Error),
}
