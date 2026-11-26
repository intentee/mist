use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;

#[tokio::test]
async fn idle_driver_shuts_down_cleanly() {
    let driver = tiny_engine_driver().unwrap();

    driver.client().until_ready().await;

    assert!(matches!(driver.shutdown(), Ok(_backend)));
}
