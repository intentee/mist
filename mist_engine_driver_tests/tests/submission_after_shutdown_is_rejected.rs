use std::num::NonZeroUsize;

use mist_engine_client::engine_client_error::EngineClientError;
use mist_engine_driver_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;

#[tokio::test]
async fn submission_after_shutdown_is_rejected() {
    let driver = tiny_engine_driver().unwrap();
    let engine_client = driver.client();

    driver.shutdown().unwrap();

    assert!(matches!(
        engine_client
            .submit_generation(greedy_generation_request(vec![1], NonZeroUsize::MIN))
            .await,
        Err(EngineClientError::EngineStopped(_))
    ));
}
