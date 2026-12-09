use tokio::net::TcpListener;

use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_http_node_lifecycle_tests::tiny_mist_server::tiny_mist_server;

#[tokio::test]
async fn server_reports_an_engine_that_failed_when_it_shuts_down() {
    let mist_server = tiny_mist_server(
        TinyEngineThreadParts::load()
            .unwrap()
            .without_backend_batch_rows()
            .start()
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(matches!(
        mist_server
            .serve(
                TcpListener::bind("127.0.0.1:0").await.unwrap(),
                || Ok(()),
                async {}
            )
            .await,
        Err(MistServerError::EngineThreadEndedWithFailure(
            EngineThreadError::InferenceEngineFailed(_)
        ))
    ));
}
