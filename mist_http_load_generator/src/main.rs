mod mist_bench_error;

use clap::Parser;

use mist_http_load_generator::bench_command::BenchCommand;

use crate::mist_bench_error::MistBenchError;

fn main() -> Result<(), MistBenchError> {
    BenchCommand::parse()
        .run()
        .map_err(|source| MistBenchError::Command { source })
}
