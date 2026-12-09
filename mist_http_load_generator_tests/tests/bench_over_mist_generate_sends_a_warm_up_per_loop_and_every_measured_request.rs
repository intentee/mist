use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test]
async fn bench_over_mist_generate_sends_a_warm_up_per_loop_and_every_measured_request() {
    let engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let mut output = Vec::new();

    engine
        .bench_command(&["mist-generate"], "1,2")
        .unwrap()
        .run_writing_reports_to(&mut output)
        .await
        .unwrap();

    assert_eq!(
        [
            engine.shut_down_and_count_served_requests().await.unwrap(),
            String::from_utf8(output).unwrap().lines().count()
        ],
        [1 + 2 + 1 + 4, 2]
    );
}
