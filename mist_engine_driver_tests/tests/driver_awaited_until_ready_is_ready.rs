use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;

#[tokio::test]
async fn driver_awaited_until_ready_is_ready() {
    let driver = tiny_engine_driver().unwrap().until_ready().await;

    assert!(matches!(
        driver.map(|driver| driver.client().readiness()),
        Ok(EngineReadiness::Ready)
    ));
}
