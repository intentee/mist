use thiserror::Error;

use mist_bench::mist_bench_command_error::MistBenchCommandError;

#[derive(Debug, Error)]
pub enum MistBenchError {
    #[error("the benchmark failed")]
    Command {
        #[source]
        source: MistBenchCommandError,
    },
}
