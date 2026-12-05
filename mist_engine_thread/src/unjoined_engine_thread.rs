use std::thread::JoinHandle;

use mist_backend::backend::Backend;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::engine_thread_error::EngineThreadError;

pub struct UnjoinedEngineThread<
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
> {
    pub join_handle:
        JoinHandle<Result<TBackend, EngineThreadError<TBackend, TTokenConstraint::Error>>>,
}
