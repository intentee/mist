use std::net::SocketAddr;
use std::path::Path;
use std::process::ExitStatus;
use std::process::Stdio;

use rustix::process;
use rustix::process::Pid;
use rustix::process::Signal;
use tokio::io::AsyncBufReadExt;
use tokio::io::BufReader;
use tokio::process::Child;
use tokio::process::Command;

use crate::model_trials_error::ModelTrialsError;

pub struct MistServeProcess {
    pub address: SocketAddr,
    served_model_id: &'static str,
    process: Child,
}

impl MistServeProcess {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of a `mist serve` process that cannot be spawned, or of one that does not announce the address it serves the model at.
    pub async fn start(
        mist_binary: &Path,
        served_model_id: &'static str,
    ) -> Result<Self, ModelTrialsError> {
        let mut process = Command::new("setpriv")
            .args(["--pdeathsig", "INT", "--"])
            .arg(mist_binary)
            .args(["serve", served_model_id, "127.0.0.1:0"])
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|source| ModelTrialsError::ServingProcessNotSpawned {
                served_model_id,
                source,
            })?;
        let output = process
            .stdout
            .take()
            .ok_or(ModelTrialsError::ServingProcessStdoutNotPiped { served_model_id })?;
        let mut announcement = String::new();

        BufReader::new(output)
            .read_line(&mut announcement)
            .await
            .map_err(|source| ModelTrialsError::ServingAnnouncementNotRead {
                served_model_id,
                source,
            })?;

        let announced_address = announcement
            .strip_prefix(&format!("mist serves {served_model_id} at "))
            .and_then(|announced_address| announced_address.strip_suffix('\n'))
            .ok_or_else(|| ModelTrialsError::UnexpectedServingAnnouncement {
                served_model_id,
                announcement: announcement.clone(),
            })?;
        let address = announced_address.parse::<SocketAddr>().map_err(|source| {
            ModelTrialsError::ServingAddressNotParsed {
                served_model_id,
                announced_address: announced_address.to_owned(),
                source,
            }
        })?;

        Ok(Self {
            address,
            served_model_id,
            process,
        })
    }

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
