use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn failure_after_the_warm_up_fails_the_bench() {
    let engine = FixtureEngineReply::ServerErrorAfterTheFirstRequest
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "2")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::ResponseStatusNotOk { status: 500, .. })
    ));
}
