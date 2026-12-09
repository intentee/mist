use std::path::Path;
use std::process::ExitStatus;
use std::process::Stdio;

use tokio::io::AsyncBufReadExt;
use tokio::io::BufReader;
use tokio::io::Lines;
use tokio::process::ChildStdout;
use tokio::process::Command;

use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;

use crate::mist_serve_child::MistServeChild;
use crate::mist_serve_process::MistServeProcess;
use crate::model_trials_error::ModelTrialsError;

pub struct LoadingMistServeProcess {
    child: MistServeChild,
    announcements: Lines<BufReader<ChildStdout>>,
}

impl LoadingMistServeProcess {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of a `mist serve` process that cannot be spawned, or of one that does not announce that it loads the model.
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
        let mut announcements = BufReader::new(
            process
                .stdout
                .take()
                .ok_or(ModelTrialsError::ServingProcessStdoutNotPiped { served_model_id })?,
        )
        .lines();
        let announcement = announcements
            .next_line()
            .await
            .map_err(|source| ModelTrialsError::LoadingAnnouncementNotRead {
                served_model_id,
                source,
            })?
            .ok_or(ModelTrialsError::LoadingAnnouncementMissing { served_model_id })?;

        if announcement == (MistCommandAnnouncement::Loads { served_model_id }).to_string() {
            Ok(Self {
                child: MistServeChild {
                    served_model_id,
                    process,
                },
                announcements,
            })
        } else {
            Err(ModelTrialsError::UnexpectedLoadingAnnouncement {
                served_model_id,
                announcement,
            })
        }
    }

    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of an interrupt that cannot be sent to the `mist serve` process, or of its exit that cannot be awaited.
    pub async fn interrupt_and_wait(self) -> Result<ExitStatus, ModelTrialsError> {
        self.child.interrupt_and_wait().await
    }

    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of a `mist serve` process that does not announce the address it serves the model at.
    pub async fn serving(mut self) -> Result<MistServeProcess, ModelTrialsError> {
        let served_model_id = self.child.served_model_id;
        let announcement = self
            .announcements
            .next_line()
            .await
            .map_err(|source| ModelTrialsError::ServingAnnouncementNotRead {
                served_model_id,
                source,
            })?
            .ok_or(ModelTrialsError::ServingAnnouncementMissing { served_model_id })?;
        let address = MistCommandAnnouncement::served_address(&announcement, served_model_id)
            .map_err(|source| ModelTrialsError::ServingAnnouncementNotParsed {
                served_model_id,
                source,
            })?;

        Ok(MistServeProcess {
            address,
            child: self.child,
        })
    }
}
