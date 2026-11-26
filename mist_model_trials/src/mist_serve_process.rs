use std::io::BufRead;
use std::io::BufReader;
use std::net::SocketAddr;
use std::net::TcpListener;
use std::path::Path;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;

use crate::model_trials_error::ModelTrialsError;

pub struct MistServeProcess {
    pub address: SocketAddr,
    served_model_id: &'static str,
    process: Child,
}

impl MistServeProcess {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of an address that cannot be reserved, of a `mist serve` process that cannot be spawned, or of one that does not announce that it serves the model at that address.
    pub fn start(
        mist_binary: &Path,
        served_model_id: &'static str,
    ) -> Result<Self, ModelTrialsError> {
        let address = TcpListener::bind("127.0.0.1:0")
            .and_then(|listener| listener.local_addr())
            .map_err(|source| ModelTrialsError::ServingAddressNotReserved {
                served_model_id,
                source,
            })?;
        let mut process = Command::new(mist_binary)
            .args(["serve", served_model_id, &address.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|source| ModelTrialsError::ServingProcessNotSpawned {
                served_model_id,
                source,
            })?;
        let mut announcement = String::new();

        process
            .stdout
            .take()
            .ok_or(ModelTrialsError::ServingProcessStdoutNotPiped { served_model_id })
            .and_then(|output| {
                BufReader::new(output)
                    .read_line(&mut announcement)
                    .map_err(|source| ModelTrialsError::ServingAnnouncementNotRead {
                        served_model_id,
                        source,
                    })
            })?;

        if announcement == format!("mist serves {served_model_id} at {address}\n") {
            Ok(Self {
                address,
                served_model_id,
                process,
            })
        } else {
            process
                .kill()
                .and_then(|()| process.wait())
                .map_err(|source| ModelTrialsError::ServingProcessExitNotAwaited {
                    served_model_id,
                    source,
                })?;

            Err(ModelTrialsError::UnexpectedServingAnnouncement {
                served_model_id,
                announcement,
            })
        }
    }

    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of an interrupt that cannot be sent, or of a `mist serve` process that does not exit successfully after it.
    pub fn interrupt_and_wait(mut self) -> Result<(), ModelTrialsError> {
        let served_model_id = self.served_model_id;

        Command::new("kill")
            .args(["-INT", &self.process.id().to_string()])
            .status()
            .map_err(|source| ModelTrialsError::ServingInterruptNotSent {
                served_model_id,
                source,
            })
            .and_then(|kill_status| {
                if kill_status.success() {
                    Ok(())
                } else {
                    Err(ModelTrialsError::ServingInterruptCommandFailed {
                        served_model_id,
                        kill_status,
                    })
                }
            })?;

        self.process
            .wait()
            .map_err(|source| ModelTrialsError::ServingProcessExitNotAwaited {
                served_model_id,
                source,
            })
            .and_then(|exit_status| {
                if exit_status.success() {
                    Ok(())
                } else {
                    Err(ModelTrialsError::ServingProcessFailed {
                        served_model_id,
                        exit_status,
                    })
                }
            })
    }
}
