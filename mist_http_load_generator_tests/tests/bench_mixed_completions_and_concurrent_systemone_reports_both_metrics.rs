use serde_json::Value;

use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn bench_mixed_completions_and_concurrent_systemone_reports_both_metrics() {
    let fixture_engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let mut output = Vec::new();
    fixture_engine
        .bench_command_with_extra_flags(
            &[
                "--concurrent-systemone-workers",
                "2",
                "--concurrent-systemone-mode",
                "balanced",
            ],
            &["openai-completions", "--model", "qwen4-35b-a3b", "--stream"],
            "2",
        )
        .unwrap()
        .run_writing_reports_to(&mut output)
        .await
        .unwrap();
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert!(report.get("ttft_p50_s").is_some_and(Value::is_f64));
    assert!(
        report
            .get("decision_requests_per_s")
            .is_some_and(Value::is_f64)
    );
    assert!(
        fixture_engine
            .shut_down_and_count_served_requests()
            .await
            .unwrap()
            >= 5
    );

    let failing_engine = FixtureEngineReply::ServerErrorAfterTheFirstRequest
        .spawn_engine()
        .await
        .unwrap();
    let error = failing_engine
        .bench_command_with_extra_flags(
            &["--concurrent-systemone-workers", "1"],
            &["openai-completions", "--model", "qwen4-35b-a3b"],
            "1",
        )
        .unwrap()
        .run_writing_reports_to(&mut Vec::new())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        MistBenchCommandError::ResponseStatusNotOk { .. }
    ));
    let _: usize = failing_engine
        .shut_down_and_count_served_requests()
        .await
        .unwrap();
}
