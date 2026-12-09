use thiserror::Error;

use mist_cli::mist_command_error::MistCommandError;

#[derive(Debug, Error)]
pub enum MistError {
    #[error("the command failed")]
    Command {
        #[source]
        source: MistCommandError,
    },
}
