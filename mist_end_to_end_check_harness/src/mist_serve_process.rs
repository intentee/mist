use std::net::SocketAddr;
use std::process::ExitStatus;

use crate::mist_serve_child::MistServeChild;
use crate::model_trials_error::ModelTrialsError;

pub struct MistServeProcess {
    pub address: SocketAddr,
    pub child: MistServeChild,
}

impl MistServeProcess {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of an interrupt that cannot be sent to the `mist serve` process, or of its exit that cannot be awaited.
    pub async fn interrupt_and_wait(self) -> Result<ExitStatus, ModelTrialsError> {
        self.child.interrupt_and_wait().await
    }
}
