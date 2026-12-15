use std::io;
use std::io::Write;
use std::net::SocketAddr;
use std::num::NonZeroU32;

use clap::Parser;
use tokio::runtime::Builder;

use crate::bench_api::BenchApi;
use crate::closed_loop::ClosedLoop;
use crate::closed_loop_report::ClosedLoopReport;
use crate::concurrent_decision_load::ConcurrentDecisionLoad;
use crate::mist_bench_command_error::MistBenchCommandError;
use crate::seeded_prompts::SeededPrompts;

#[derive(Clone, Debug, Eq, Parser, PartialEq)]
pub struct BenchCommand {
    #[command(subcommand)]
    api: BenchApi,
    #[arg(long)]
    address: SocketAddr,
    #[arg(long, value_delimiter = ',', required = true)]
    concurrencies: Vec<NonZeroU32>,
    #[arg(long)]
    measured_requests_per_unit_of_concurrency: NonZeroU32,
    #[arg(long)]
    input_tokens: NonZeroU32,
    #[arg(long)]
    output_tokens: NonZeroU32,
    #[arg(long)]
    token_id_exclusive_upper_bound: NonZeroU32,
    #[arg(long)]
    seed: u64,
    #[arg(long)]
    concurrent_systemone_workers: Option<NonZeroU32>,
    #[arg(long, default_value = "qwen4-35b-a3b")]
    concurrent_systemone_model: String,
    #[arg(long, default_value = "balanced")]
    concurrent_systemone_mode: String,
    #[arg(long, default_value_t = NonZeroU32::MIN)]
    concurrent_systemone_questions: NonZeroU32,
    #[arg(long, default_value_t = NonZeroU32::MIN.saturating_add(3))]
    concurrent_systemone_options: NonZeroU32,
}

impl BenchCommand {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a runtime that cannot be built, of a closed loop that fails, or of a report that cannot be written.
    pub fn run(self) -> Result<(), MistBenchCommandError> {
        Builder::new_multi_thread()
            .enable_io()
            .build()
            .map_err(MistBenchCommandError::AsyncRuntimeNotBuilt)
            .and_then(|runtime| runtime.block_on(self.run_writing_reports_to(&mut io::stdout())))
    }

    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a closed loop that fails or of a report that cannot be written.
    pub async fn run_writing_reports_to(
        &self,
        output: &mut (dyn Write + Send),
    ) -> Result<(), MistBenchCommandError> {
        let concurrent_decision_load =
            self.concurrent_systemone_workers
                .map(|worker_count| ConcurrentDecisionLoad {
                    worker_count,
                    api: BenchApi::MistSystemOne {
                        model: self.concurrent_systemone_model.clone(),
                        mode: self.concurrent_systemone_mode.clone(),
                        questions: self.concurrent_systemone_questions,
                        options: self.concurrent_systemone_options,
                    },
                });
        for &concurrency in &self.concurrencies {
            let closed_loop = ClosedLoop {
                api: self.api.clone(),
                address: self.address,
                prompts: SeededPrompts {
                    seed: self.seed,
                    token_id_exclusive_upper_bound: self.token_id_exclusive_upper_bound,
                    prompt_token_count: self.input_tokens,
                },
                requested_output_token_count: self.output_tokens,
                concurrency,
                measured_request_count: concurrency
                    .saturating_mul(self.measured_requests_per_unit_of_concurrency),
                concurrent_decision_load: concurrent_decision_load.clone(),
            };
            let timings = closed_loop.run().await?;
            let report = ClosedLoopReport {
                closed_loop,
                timings,
            };

            writeln!(output, "{}", report.json())
                .map_err(MistBenchCommandError::ReportNotWritten)?;
        }

        Ok(())
    }
}
