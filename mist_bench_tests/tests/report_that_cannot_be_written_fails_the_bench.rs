use mist_bench::mist_bench_command_error::MistBenchCommandError;
use mist_bench_tests::fixture_engine_reply::FixtureEngineReply;
use mist_bench_tests::unwritable_output::UnwritableOutput;

#[tokio::test]
async fn report_that_cannot_be_written_fails_the_bench() {
    let engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "1")
            .unwrap()
            .run_writing_reports_to(&mut UnwritableOutput)
            .await,
        Err(MistBenchCommandError::ReportNotWritten(_))
    ));
}
