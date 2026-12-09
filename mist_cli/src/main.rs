mod mist_error;

use clap::Parser;

use mist_cli::mist_command::MistCommand;

use crate::mist_error::MistError;

fn main() -> Result<(), MistError> {
    MistCommand::parse()
        .run()
        .map_err(|source| MistError::Command { source })
}
