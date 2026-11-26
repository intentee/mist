use tokio::net::TcpListener;

use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_server::mist_server_error::MistServerError;
use mist_server_tests::tiny_mist_server::tiny_mist_server;

#[tokio::test]
async fn server_reports_an_engine_that_failed_when_it_shuts_down() {
    let mist_server = tiny_mist_server(
        TinyEngineDriverParts::load()
            .unwrap()
            .without_backend_state_slots()
            .start()
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(matches!(
        mist_server
            .serve(TcpListener::bind("127.0.0.1:0").await.unwrap(), async {})
            .await,
        Err(MistServerError::EngineShutdownFailed(
            EngineDriverError::InferenceEngineFailed(_)
        ))
    ));
}
