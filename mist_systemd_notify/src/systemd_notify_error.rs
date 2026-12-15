use std::io;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SystemdNotifyError {
    #[error("abstract systemd notify socket name is invalid")]
    InvalidAbstractSocketName(#[source] io::Error),
    #[error("systemd notify state `{state}` cannot be sent")]
    NotificationNotSent {
        state: &'static str,
        #[source]
        source: io::Error,
    },
}
