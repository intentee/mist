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

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use std::net::Ipv4Addr;
    #[cfg(feature = "cuda")]
    use std::net::SocketAddr;
    #[cfg(feature = "cuda")]
    use std::num::NonZeroU32;
    #[cfg(feature = "cuda")]
    use std::num::NonZeroUsize;
    #[cfg(feature = "cuda")]
    use std::path::PathBuf;

    use clap::Parser;

    use super::MistCommand;
    use crate::mist_subcommand::MistSubcommand;

    #[test]
    fn fetch_subcommand_parses_model_id() {
        let parsed = MistCommand::try_parse_from(["mist", "fetch", "qwen4-35b-a3b"]).unwrap();
        assert_eq!(
            parsed.subcommand,
            MistSubcommand::Fetch {
                served_model_id: "qwen4-35b-a3b".to_owned(),
            }
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn serve_subcommand_parses_optional_max_active_slots_and_checkpoint_dir() {
        let parsed = MistCommand::try_parse_from([
            "mist",
            "serve",
            "qwen4-35b-a3b",
            "--max-active-slots",
            "32",
            "--decision-decode-window",
            "5",
            "--max-decision-slots",
            "4",
            "--checkpoint-dir",
            "/srv/models/qwen4-35b-a3b-nvfp4",
        ])
        .unwrap();
        assert_eq!(
            parsed.subcommand,
            MistSubcommand::Serve {
                served_model_id: "qwen4-35b-a3b".to_owned(),
                listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 8080)),
                max_active_slots: NonZeroU32::new(32),
                decision_decode_window: 5,
                max_decision_slots: NonZeroUsize::new(4),
                checkpoint_dir: Some(PathBuf::from("/srv/models/qwen4-35b-a3b-nvfp4")),
            }
        );
    }
}
