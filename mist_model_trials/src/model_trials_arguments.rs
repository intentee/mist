use std::path::PathBuf;

use clap::Parser;

#[derive(Clone, Debug, Eq, Parser, PartialEq)]
pub struct ModelTrialsArguments {
    #[arg(long)]
    pub mist_binary: PathBuf,
}
