use clap::Parser;

use crate::mist_command_error::MistCommandError;
use crate::mist_subcommand::MistSubcommand;

#[derive(Clone, Debug, Eq, Parser, PartialEq)]
pub struct MistCommand {
    #[command(subcommand)]
    pub subcommand: MistSubcommand,
}

impl MistCommand {
    /// # Errors
    ///
    /// Returns the [`MistCommandError`] of the subcommand.
    pub fn run(&self) -> Result<(), MistCommandError> {
        self.subcommand.run()
    }
}
