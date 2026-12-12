use std::io;

use thiserror::Error;
use tokio::task::JoinError;

#[derive(Debug, Error)]
pub enum MistBenchTestsError {
    #[error("the fixture engine cannot listen on a local address")]
    ListenerNotBound(#[source] io::Error),
    #[error("the fixture engine's listening address cannot be read")]
    ListeningAddressNotRead(#[source] io::Error),
    #[error("the benchmark command arguments do not parse")]
    BenchCommandNotParsed(#[source] clap::Error),
    #[error("the fixture engine stopped serving before it was told to shut down")]
    FixtureEngineStoppedBeforeItsShutdown,
    #[error("the task serving the fixture engine cannot be joined")]
    FixtureEngineTaskNotJoined(#[source] JoinError),
    #[error("the fixture engine failed while serving")]
    FixtureEngineServingFailed(#[source] io::Error),
}
