use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn openai_completion_response_without_usage_fails_the_bench() {
    let engine = FixtureEngineReply::EmptyJsonObject
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["openai-completions", "--model", "fixture-model"], "1")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::OpenAiResponseWithoutCompletionTokensCount { response_body })
            if response_body == serde_json::json!({})
    ));
}
