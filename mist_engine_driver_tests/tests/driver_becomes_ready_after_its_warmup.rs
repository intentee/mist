use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;

#[tokio::test]
async fn driver_becomes_ready_after_its_warmup() {
    let mut engine_client = tiny_engine_driver().unwrap().client();

    engine_client.until_ready().await;

    assert_eq!(engine_client.readiness(), EngineReadiness::Ready);
}
