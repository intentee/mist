use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use clap::Parser;
use futures_util::TryFutureExt;
use futures_util::future;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use mist_http_load_generator::bench_command::BenchCommand;

use crate::mist_bench_tests_error::MistBenchTestsError;

#[derive(Debug)]
pub struct FixtureEngine {
    pub(crate) address: SocketAddr,
    pub(crate) served_request_count: Arc<AtomicUsize>,
    pub(crate) shutdown: oneshot::Sender<()>,
    pub(crate) serving: JoinHandle<io::Result<()>>,
}

impl FixtureEngine {
    /// # Errors
    ///
    /// Returns [`MistBenchTestsError::BenchCommandNotParsed`] when the arguments do not parse.
    pub fn bench_command(
        &self,
        api_arguments: &[&str],
        concurrencies: &str,
    ) -> Result<BenchCommand, MistBenchTestsError> {
        self.bench_command_with_extra_flags(&[], api_arguments, concurrencies)
    }

    /// # Errors
    ///
    /// Returns [`MistBenchTestsError::BenchCommandNotParsed`] when the arguments do not parse.
    pub fn bench_command_with_extra_flags(
        &self,
        extra_flags: &[&str],
        api_arguments: &[&str],
        concurrencies: &str,
    ) -> Result<BenchCommand, MistBenchTestsError> {
        BenchCommand::try_parse_from(
            [
                "mist_http_load_generator",
                "--address",
                &self.address.to_string(),
                "--concurrencies",
                concurrencies,
                "--measured-requests-per-unit-of-concurrency",
                "2",
                "--input-tokens",
                "16",
                "--output-tokens",
                "4",
                "--token-id-exclusive-upper-bound",
                "1000",
                "--seed",
                "1",
            ]
            .iter()
            .chain(extra_flags)
            .chain(api_arguments),
        )
        .map_err(MistBenchTestsError::BenchCommandNotParsed)
    }

    /// # Errors
    ///
    /// Returns the [`MistBenchTestsError`] of a fixture engine that stopped before its shutdown, whose task cannot be joined, or whose serving failed.
    pub async fn shut_down_and_count_served_requests(self) -> Result<usize, MistBenchTestsError> {
        let Self {
            served_request_count,
            shutdown,
            serving,
            ..
        } = self;

        future::ready(
            shutdown
                .send(())
                .ok()
                .ok_or(MistBenchTestsError::FixtureEngineStoppedBeforeItsShutdown),
        )
        .and_then(|()| serving.map_err(MistBenchTestsError::FixtureEngineTaskNotJoined))
        .and_then(|served| {
            future::ready(served.map_err(MistBenchTestsError::FixtureEngineServingFailed))
        })
        .map_ok(|()| served_request_count.load(Ordering::Relaxed))
        .await
    }
}
