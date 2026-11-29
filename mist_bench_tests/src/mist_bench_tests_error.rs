use thiserror::Error;

#[derive(Debug, Error)]
pub enum MistBenchTestsError {
    #[error("the fixture engine cannot listen on a local address")]
    ListenerNotBound(#[source] std::io::Error),
    #[error("the fixture engine's listening address cannot be read")]
    ListeningAddressNotRead(#[source] std::io::Error),
    #[error("the benchmark command arguments do not parse")]
    BenchCommandNotParsed(#[source] clap::Error),
}
