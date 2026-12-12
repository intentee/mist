use std::thread;

use tokio::task;

use mist_http_load_generator_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test(flavor = "multi_thread")]
async fn bench_command_runs_on_its_own_runtime() {
    let engine = FixtureEngineReply::RequestedTokens
        .spawn_engine()
        .await
        .unwrap();
    let command = engine
        .bench_command(&["openai-completions", "--model", "fixture-model"], "1")
        .unwrap();
    let running = thread::spawn(move || command.run());

    assert!(
        task::spawn_blocking(move || running.join())
            .await
            .unwrap()
            .unwrap()
            .is_ok()
    );
}
