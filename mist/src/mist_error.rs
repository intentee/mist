use thiserror::Error;

use mist::mist_command_error::MistCommandError;

#[derive(Debug, Error)]
pub enum MistError {
    #[error("the command failed")]
    Command {
        #[source]
        source: MistCommandError,
    },
}
