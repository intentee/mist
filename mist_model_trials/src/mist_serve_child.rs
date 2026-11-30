use std::process::ExitStatus;

use rustix::process;
use rustix::process::Pid;
use rustix::process::Signal;
use tokio::process::Child;

use crate::model_trials_error::ModelTrialsError;

pub struct MistServeChild {
    pub served_model_id: &'static str,
    pub process: Child,
}

impl MistServeChild {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of an interrupt that cannot be sent to the `mist serve` process, or of its exit that cannot be awaited.
    pub async fn interrupt_and_wait(mut self) -> Result<ExitStatus, ModelTrialsError> {
        let served_model_id = self.served_model_id;
        let process_id = self
            .process
            .id()
            .ok_or(ModelTrialsError::ServingProcessAlreadyAwaited { served_model_id })?;
        let raw_process_id = i32::try_from(process_id).map_err(|source| {
            ModelTrialsError::ServingProcessIdExceedsI32 {
                served_model_id,
                process_id,
                source,
            }
        })?;
        let pid = Pid::from_raw(raw_process_id)
            .ok_or(ModelTrialsError::ServingProcessIdZero { served_model_id })?;

        process::kill_process(pid, Signal::INT).map_err(|source| {
            ModelTrialsError::ServingInterruptNotSent {
                served_model_id,
                source,
            }
        })?;

        self.process
            .wait()
            .await
            .map_err(|source| ModelTrialsError::ServingProcessExitNotAwaited {
                served_model_id,
                source,
            })
    }
}
