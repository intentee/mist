use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn response_with_an_error_status_fails_the_bench() {
    let engine = FixtureEngineReply::ServerError
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["openai-completions", "--model", "fixture-model"], "1")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::ResponseStatusNotOk { status: 500, body })
            if body == serde_json::to_vec(&serde_json::json!({"error": "the fixture engine answers with an error"})).unwrap()
    ));
}
