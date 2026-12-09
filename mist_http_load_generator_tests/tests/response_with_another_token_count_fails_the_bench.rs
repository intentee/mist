use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn response_with_another_token_count_fails_the_bench() {
    let engine = FixtureEngineReply::OneTokenFewer
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "1")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::GeneratedTokenCountMismatch {
            generated_token_count: 3,
            requested_output_token_count: 4,
        })
    ));
}
