use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::convert;
use std::iter;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use tokio::sync::mpsc::Receiver;
use tokio::sync::mpsc::error::TryRecvError;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::engine_step_events::EngineStepEvents;
use mist_continuous_batching_engine::generation_event::GenerationEvent;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_engine_client::engine_command::EngineCommand;
use mist_engine_client::generation_sender::GenerationSender;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::engine_thread_error::EngineThreadError;
use crate::engine_warmup::EngineWarmup;
use crate::readiness_channel::ReadinessChannel;

pub struct EngineLoop<TBackend: Backend, TTokenConstraint: TokenConstraint> {
    pub engine: InferenceEngine<TBackend, TTokenConstraint>,
    pub commands: Receiver<EngineCommand<TBackend, TTokenConstraint>>,
    pub readiness: ReadinessChannel,
    pub shutdown_requested: Arc<AtomicBool>,
    pub generation_senders: BTreeMap<GenerationId, GenerationSender<TTokenConstraint::Error>>,
    pub pending_events: Option<EngineStepEvents<TTokenConstraint::Error>>,
    pub buffered_commands: VecDeque<EngineCommand<TBackend, TTokenConstraint>>,
}

impl<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint>
    EngineLoop<TBackend, TTokenConstraint>
{
    pub fn run(
        mut self,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<TBackend, EngineThreadError<TBackend, TTokenConstraint::Error>> {
        let outcome = self
            .warm_up(engine_warmup)
            .and_then(|()| self.serve_commands());

        outcome.map(|()| self.engine.into_backend())
    }

    fn cancel_abandoned_generations(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        let mut abandoned_ids = BTreeSet::new();
        self.generation_senders
            .extract_if(.., |_, GenerationSender { outcome, .. }| {
                outcome.is_closed()
            })
            .try_for_each(|(generation_id, _)| {
                abandoned_ids.insert(generation_id);
                self.engine
                    .cancel_generation(generation_id)
                    .map_err(EngineThreadError::InferenceEngineFailed)
            })
            .and_then(|()| {
                if let Some(pending) = &mut self.pending_events {
                    Self::discard_events_for_generations(pending, &abandoned_ids);
                }
                if self.engine.has_work() {
                    Ok(())
                } else {
                    self.flush_pending_events()
                }
            })
    }

    fn cancel_stalled_generations(
        &mut self,
        stalled_generation_ids: &BTreeSet<GenerationId>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        stalled_generation_ids
            .iter()
            .try_for_each(|&generation_id| {
                self.generation_senders.remove(&generation_id);
                self.engine
                    .cancel_generation(generation_id)
                    .map_err(EngineThreadError::InferenceEngineFailed)
            })
    }

    fn discard_events_for_generations(
        EngineStepEvents { generation_events }: &mut EngineStepEvents<TTokenConstraint::Error>,
        removed_generation_ids: &BTreeSet<GenerationId>,
    ) {
        generation_events.retain(|event| {
            let generation_id = match event {
                GenerationEvent::Ended { generation_id, .. }
                | GenerationEvent::TokenGenerated { generation_id, .. } => generation_id,
            };
            !removed_generation_ids.contains(generation_id)
        });
    }

    fn drain_incoming_commands_while_gpu_runs(&mut self) {
        while let Ok(command) = self.commands.try_recv() {
            self.buffered_commands.push_back(command);
        }
    }

    fn flush_pending_events(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        self.pending_events.take().map_or(Ok(()), |events| {
            let mut stalled_generation_ids = BTreeSet::new();
            self.route_events_recording_stalled(events, &mut stalled_generation_ids)
                .and_then(|()| self.cancel_stalled_generations(&stalled_generation_ids))
        })
    }

    fn handle_command(
        &mut self,
        command: EngineCommand<TBackend, TTokenConstraint>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        match command {
            EngineCommand::Submit {
                request,
                generation_sender,
                reply,
            } => {
                if generation_sender.outcome.is_closed() {
                    return Ok(());
                }

                self.engine
                    .submit_generation(request)
                    .map_err(EngineThreadError::InferenceEngineFailed)
                    .map(|submission| {
                        if let Ok(generation_id) = &submission {
                            self.generation_senders
                                .insert(*generation_id, generation_sender);
                        }

                        let _: Result<(), _> = reply.send(submission);
                    })
            }
            EngineCommand::ReportOccupancy { reply } => {
                let _: Result<(), _> = reply.send(self.engine.occupancy());

                Ok(())
            }
            EngineCommand::Shutdown => {
                self.commands.close();

                Ok(())
            }
        }
    }

    fn route_events_recording_stalled(
        &mut self,
        EngineStepEvents { generation_events }: EngineStepEvents<TTokenConstraint::Error>,
        stalled_generation_ids: &mut BTreeSet<GenerationId>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        generation_events
            .into_iter()
            .try_for_each(|event| match event {
                GenerationEvent::Ended {
                    generation_id,
                    outcome,
                } => {
                    let was_stalled = stalled_generation_ids.remove(&generation_id);

                    self.generation_senders
                        .remove(&generation_id)
                        .ok_or(EngineThreadError::EventOfUnsubmittedGeneration { generation_id })
                        .map(
                            |GenerationSender {
                                 outcome: outcome_sender,
                                 ..
                             }| {
                                if !was_stalled {
                                    let _: Result<(), _> = outcome_sender.send(outcome);
                                }
                            },
                        )
                }
                GenerationEvent::TokenGenerated {
                    generation_id,
                    output_token,
                } => self
                    .generation_senders
                    .get(&generation_id)
                    .ok_or(EngineThreadError::EventOfUnsubmittedGeneration { generation_id })
                    .map(|GenerationSender { output_tokens, .. }| {
                        if output_tokens.try_send(output_token).is_err() {
                            stalled_generation_ids.insert(generation_id);
                        }
                    }),
            })
    }

    fn run_next_iteration(
        &mut self,
    ) -> Option<Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>>> {
        if self.shutdown_requested.load(Ordering::Acquire) {
            self.commands.close();
        }

        self.cancel_abandoned_generations()
            .map(|()| {
                if let Some(command) = self.buffered_commands.pop_front() {
                    return Some(self.handle_command(command));
                }

                match self.commands.try_recv() {
                    Ok(command) => Some(self.handle_command(command)),
                    Err(TryRecvError::Empty | TryRecvError::Disconnected)
                        if self.engine.has_work() =>
                    {
                        Some(self.step_and_route_events())
                    }
                    Err(TryRecvError::Empty) => self
                        .commands
                        .blocking_recv()
                        .map(|command| self.handle_command(command)),
                    Err(TryRecvError::Disconnected) => None,
                }
            })
            .transpose()
            .map(|outcome| outcome.and_then(convert::identity))
    }

    fn serve_commands(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        iter::from_fn(|| self.run_next_iteration()).collect()
    }

    fn step_and_route_events(
        &mut self,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        self.engine
            .begin_step()
            .map_err(EngineThreadError::InferenceEngineFailed)
            .and_then(|pending_step| {
                let mut stalled_generation_ids = BTreeSet::new();
                let route_result = self
                    .pending_events
                    .take()
                    .map_or(Ok(()), |previous_events| {
                        self.route_events_recording_stalled(
                            previous_events,
                            &mut stalled_generation_ids,
                        )
                    });
                self.drain_incoming_commands_while_gpu_runs();

                let step_result = self
                    .engine
                    .finish_step(pending_step)
                    .map_err(EngineThreadError::InferenceEngineFailed);

                route_result
                    .and_then(|()| self.cancel_stalled_generations(&stalled_generation_ids))
                    .and(step_result)
                    .and_then(|mut events| {
                        if !stalled_generation_ids.is_empty() {
                            Self::discard_events_for_generations(
                                &mut events,
                                &stalled_generation_ids,
                            );
                        }
                        self.pending_events = Some(events);
                        if self.engine.has_work() {
                            Ok(())
                        } else {
                            self.flush_pending_events()
                        }
                    })
            })
    }

    fn warm_up(
        &mut self,
        engine_warmup: EngineWarmup<TTokenConstraint>,
    ) -> Result<(), EngineThreadError<TBackend, TTokenConstraint::Error>> {
        match engine_warmup {
            EngineWarmup::Generation(generation_request) => self
                .engine
                .submit_generation(generation_request)
                .map(|submission| submission.map(drop)),
        }
        .and_then(convert::identity)
        .map_err(EngineThreadError::InferenceEngineFailed)?;

        while self.engine.has_work() {
            self.engine
                .step()
                .map_err(EngineThreadError::InferenceEngineFailed)?
                .generation_events
                .into_iter()
                .try_for_each(|event| match event {
                    GenerationEvent::Ended {
                        outcome: GenerationOutcome::Failed { failure },
                        ..
                    } => Err(EngineThreadError::WarmupGenerationFailed { failure }),
                    GenerationEvent::Ended {
                        outcome: GenerationOutcome::Finished { .. },
                        ..
                    }
                    | GenerationEvent::TokenGenerated { .. } => Ok(()),
                })?;
        }

        self.readiness.mark_ready();

        Ok(())
    }
}
