use mist_bench::mist_bench_command_error::MistBenchCommandError;
use mist_bench_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn response_with_an_error_status_fails_the_bench() {
    let engine = FixtureEngineReply::ServerError.serve().await.unwrap();

    assert!(matches!(
        engine
            .bench_command("open-ai-completions", "1")
            .unwrap()
            .write_reports(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::ResponseStatusNotOk { status: 500, body })
            if body == serde_json::json!({"error": "the fixture engine answers with an error"})
    ));
}
