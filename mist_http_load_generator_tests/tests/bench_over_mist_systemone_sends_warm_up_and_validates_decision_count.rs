use serde_json::Value;

use mist_http_load_generator::mist_bench_command_error::MistBenchCommandError;
use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn bench_over_mist_systemone_sends_warm_up_and_validates_decision_count() {
    let fixture_engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let mut output = Vec::new();
    fixture_engine
        .bench_command(
            &[
                "mist-systemone",
                "--model",
                "qwen4-35b-a3b",
                "--mode",
                "balanced",
                "--questions",
                "2",
                "--options",
                "4",
            ],
            "2",
        )
        .unwrap()
        .run_writing_reports_to(&mut output)
        .await
        .unwrap();
    let report: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(
        report.get("api").and_then(Value::as_str),
        Some("/v1/systemone")
    );
    assert_eq!(
        fixture_engine
            .shut_down_and_count_served_requests()
            .await
            .unwrap(),
        5
    );

    let missing_decisions_engine = FixtureEngineReply::EmptyJsonObject
        .spawn_engine()
        .await
        .unwrap();
    let error = missing_decisions_engine
        .bench_command(&["mist-systemone", "--model", "qwen4-35b-a3b"], "1")
        .unwrap()
        .run_writing_reports_to(&mut Vec::new())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        MistBenchCommandError::MistSystemOneResponseWithoutDecisionsArray { .. }
    ));
    let _: usize = missing_decisions_engine
        .shut_down_and_count_served_requests()
        .await
        .unwrap();
}
