use mist_bench::mist_bench_command_error::MistBenchCommandError;
use mist_bench_tests::closed_output::ClosedOutput;
use mist_bench_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn report_that_cannot_be_written_fails_the_bench() {
    let engine = FixtureEngineReply::RequestedTokens.serve().await.unwrap();

    assert!(matches!(
        engine
            .bench_command("mist-generate", "1")
            .unwrap()
            .write_reports(&mut ClosedOutput)
            .await,
        Err(MistBenchCommandError::ReportNotWritten(_))
    ));
}
