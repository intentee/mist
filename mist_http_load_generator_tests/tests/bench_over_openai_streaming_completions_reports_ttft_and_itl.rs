use serde_json::Value;

use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn bench_over_openai_streaming_completions_reports_ttft_and_itl() {
    let fixture_engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let mut output = Vec::new();
    fixture_engine
        .bench_command(
            &["openai-completions", "--model", "qwen4-35b-a3b", "--stream"],
            "2",
        )
        .unwrap()
        .run_writing_reports_to(&mut output)
        .await
        .unwrap();
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert!(report.get("ttft_p50_s").is_some_and(Value::is_f64));
    assert!(report.get("itl_p50_s").is_some_and(Value::is_f64));
    assert_eq!(
        fixture_engine
            .shut_down_and_count_served_requests()
            .await
            .unwrap(),
        5
    );

    let broken_stream_engine = FixtureEngineReply::TextInsteadOfJson
        .spawn_engine()
        .await
        .unwrap();
    let error = broken_stream_engine
        .bench_command(
            &["openai-completions", "--model", "qwen4-35b-a3b", "--stream"],
            "1",
        )
        .unwrap()
        .run_writing_reports_to(&mut Vec::new())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        MistBenchCommandError::ResponseBodyNotJson { .. }
    ));
    let _: usize = broken_stream_engine
        .shut_down_and_count_served_requests()
        .await
        .unwrap();
}
