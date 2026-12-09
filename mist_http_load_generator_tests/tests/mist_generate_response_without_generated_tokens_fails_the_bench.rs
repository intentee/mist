use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn mist_generate_response_without_generated_tokens_fails_the_bench() {
    let engine = FixtureEngineReply::EmptyJsonObject
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "1")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::MistResponseWithoutGeneratedTokensArray { response_body })
            if response_body == serde_json::json!({})
    ));
}
