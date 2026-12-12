use serde_json::error::Category;

use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn response_whose_body_is_not_json_fails_the_bench() {
    let engine = FixtureEngineReply::TextInsteadOfJson
        .spawn_engine()
        .await
        .unwrap();

    assert!(matches!(
        engine
            .bench_command(&["mist-generate"], "1")
            .unwrap()
            .run_writing_reports_to(&mut Vec::new())
            .await,
        Err(MistBenchCommandError::ResponseBodyNotJson { source, body })
            if source.classify() == Category::Syntax
                && body == "the fixture engine answers with text"
    ));
}
