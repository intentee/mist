use std::io;
use std::io::Write;
use std::net::SocketAddr;
use std::num::NonZeroU32;

use clap::Parser;
use tokio::runtime::Builder;

use crate::bench_api::BenchApi;
use crate::bench_report::BenchReport;
use crate::closed_loop::ClosedLoop;
use crate::mist_bench_command_error::MistBenchCommandError;
use crate::seeded_prompts::SeededPrompts;

#[derive(Clone, Debug, Eq, Parser, PartialEq)]
pub struct BenchCommand {
    #[command(subcommand)]
    api: BenchApi,
    #[arg(long)]
    address: SocketAddr,
    #[arg(long)]
    model: String,
    #[arg(long, value_delimiter = ',', required = true)]
    concurrencies: Vec<NonZeroU32>,
    #[arg(long)]
    rounds: NonZeroU32,
    #[arg(long)]
    input_tokens: NonZeroU32,
    #[arg(long)]
    output_tokens: NonZeroU32,
    #[arg(long)]
    token_id_limit: NonZeroU32,
    #[arg(long)]
    seed: u64,
}

impl BenchCommand {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a runtime that cannot be built, of a closed loop that fails, or of a report that cannot be written.
    pub fn run(self) -> Result<(), MistBenchCommandError> {
        Builder::new_multi_thread()
            .enable_io()
            .build()
            .map_err(MistBenchCommandError::RuntimeNotBuilt)
            .and_then(|runtime| runtime.block_on(self.write_reports(&mut io::stdout())))
    }

    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a closed loop that fails or of a report that cannot be written.
    pub async fn write_reports(
        &self,
        output: &mut (dyn Write + Send),
    ) -> Result<(), MistBenchCommandError> {
        for &concurrency in &self.concurrencies {
            let closed_loop = ClosedLoop {
                api: self.api,
                address: self.address,
                model: self.model.clone(),
                prompts: SeededPrompts {
                    seed: self.seed,
                    token_id_limit: self.token_id_limit,
                    input_token_count: self.input_tokens,
                },
                output_token_count: self.output_tokens,
                concurrency,
                request_count: concurrency.saturating_mul(self.rounds),
            };
            let timings = closed_loop.run().await?;
            let report = BenchReport {
                closed_loop,
                timings,
            };

            writeln!(output, "{}", report.json())
                .map_err(MistBenchCommandError::ReportNotWritten)?;
        }

        Ok(())
    }
}
