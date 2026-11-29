use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use clap::Parser;

use mist_bench::bench_command::BenchCommand;

use crate::mist_bench_tests_error::MistBenchTestsError;

#[derive(Clone, Debug)]
pub struct FixtureEngine {
    pub address: SocketAddr,
    pub served_request_count: Arc<AtomicUsize>,
}

impl FixtureEngine {
    /// # Errors
    ///
    /// Returns [`MistBenchTestsError::BenchCommandNotParsed`] when the arguments do not parse.
    pub fn bench_command(
        &self,
        api_subcommand: &str,
        concurrencies: &str,
    ) -> Result<BenchCommand, MistBenchTestsError> {
        BenchCommand::try_parse_from([
            "mist_bench",
            "--address",
            &self.address.to_string(),
            "--model",
            "fixture-model",
            "--concurrencies",
            concurrencies,
            "--rounds",
            "2",
            "--input-tokens",
            "16",
            "--output-tokens",
            "4",
            "--token-id-limit",
            "1000",
            "--seed",
            "1",
            api_subcommand,
        ])
        .map_err(MistBenchTestsError::BenchCommandNotParsed)
    }

    #[must_use]
    pub fn served_request_count(&self) -> usize {
        self.served_request_count.load(Ordering::Relaxed)
    }
}
