use std::thread;

use mist_bench_tests::fixture_engine_reply::FixtureEngineReply;

#[tokio::test(flavor = "multi_thread")]
async fn bench_command_runs_on_its_own_runtime() {
    let engine = FixtureEngineReply::RequestedTokens.serve().await.unwrap();
    let command = engine.bench_command("open-ai-completions", "1").unwrap();
    let running = thread::spawn(move || command.run());

    assert!(
        tokio::task::spawn_blocking(move || running.join())
            .await
            .unwrap()
            .unwrap()
            .is_ok()
    );
}
