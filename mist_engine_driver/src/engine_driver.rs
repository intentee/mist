use std::collections::BTreeMap;
use std::convert;
use std::thread;
use std::thread::JoinHandle;

use tokio::sync::mpsc;
use tokio::sync::watch;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::engine_driver_error::EngineDriverError;
use crate::engine_loop::EngineLoop;
use crate::engine_warmup::EngineWarmup;

pub struct EngineDriver<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint> {
    engine_client: EngineClient<TBackend, TTokenConstraint>,
    engine_thread:
        JoinHandle<Result<TBackend, EngineDriverError<TBackend, TTokenConstraint::Error>>>,
}

impl<TBackend, TTokenConstraint> EngineDriver<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + 'static> + Send + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    /// # Errors
    ///
    /// Returns [`EngineDriverError::ThreadNotSpawnable`] when the operating system refuses the engine thread.
    pub fn start(
        engine: InferenceEngine<TBackend, TTokenConstraint>,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<Self, EngineDriverError<TBackend, TTokenConstraint::Error>> {
        let (command_sender, commands) = mpsc::unbounded_channel();
        let (readiness_sender, readiness) = watch::channel(EngineReadiness::WarmingUp);

        thread::Builder::new()
            .name("mist-engine".to_owned())
            .spawn(move || {
                EngineLoop {
                    engine,
                    commands,
                    readiness: readiness_sender,
                    generation_senders: BTreeMap::new(),
                    decision_row_readout_vectors_senders: BTreeMap::new(),
                }
                .run(engine_warmup)
            })
            .map(|engine_thread| Self {
                engine_client: EngineClient::new(command_sender, readiness),
                engine_thread,
            })
            .map_err(EngineDriverError::ThreadNotSpawnable)
    }

    /// # Errors
    ///
    /// Returns the [`EngineDriverError`] the engine stopped with before it became ready, or [`EngineDriverError::StoppedBeforeReady`] with its backend when it stopped without a failure.
    pub async fn until_ready(
        self,
    ) -> Result<Self, EngineDriverError<TBackend, TTokenConstraint::Error>> {
        match self.client().until_ready().await {
            EngineReadiness::Ready => Ok(self),
            EngineReadiness::Stopped | EngineReadiness::WarmingUp => Err(self
                .shutdown()
                .map(Box::new)
                .map_or_else(convert::identity, EngineDriverError::StoppedBeforeReady)),
        }
    }

    #[must_use]
    pub fn client(&self) -> EngineClient<TBackend, TTokenConstraint> {
        self.engine_client.clone()
    }

    /// # Errors
    ///
    /// Returns [`EngineDriverError::InferenceEngineFailed`] when the engine stopped on a failure, or [`EngineDriverError::ThreadPanicked`] when its thread panicked.
    pub fn shutdown(
        self,
    ) -> Result<TBackend, EngineDriverError<TBackend, TTokenConstraint::Error>> {
        let Self {
            engine_client,
            engine_thread,
        } = self;

        engine_client.request_shutdown();
        drop(engine_client);

        engine_thread
            .join()
            .map_err(EngineDriverError::ThreadPanicked)
            .and_then(|outcome| outcome)
    }
}
