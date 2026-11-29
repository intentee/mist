use mist_bench_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn bench_over_openai_completions_sends_a_warm_up_and_every_round_of_requests() {
    let engine = FixtureEngineReply::RequestedTokens.serve().await.unwrap();
    let mut output = Vec::new();

    engine
        .bench_command("open-ai-completions", "3")
        .unwrap()
        .write_reports(&mut output)
        .await
        .unwrap();

    assert_eq!(
        [
            engine.served_request_count(),
            String::from_utf8(output).unwrap().lines().count()
        ],
        [1 + 6, 1]
    );
}
