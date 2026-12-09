use std::io;

use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn report_that_cannot_be_written_fails_the_bench() {
    let engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let (pipe_reader, mut pipe_writer_without_a_reader) = io::pipe().unwrap();

    drop(pipe_reader);

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "1")
            .unwrap()
            .run_writing_reports_to(&mut pipe_writer_without_a_reader)
            .await,
        Err(MistBenchCommandError::ReportNotWritten(_))
    ));
}
