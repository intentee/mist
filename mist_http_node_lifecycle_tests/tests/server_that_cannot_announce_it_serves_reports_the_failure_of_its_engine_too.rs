use std::io;
use std::io::Write;

use tokio::net::TcpListener;

use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_http_node_lifecycle_tests::tiny_mist_server::tiny_mist_server;

#[tokio::test]
async fn server_that_cannot_announce_it_serves_reports_the_failure_of_its_engine_too() {
    let (pipe_reader, mut pipe_writer_without_a_reader) = io::pipe().unwrap();
    drop(pipe_reader);
    let mist_server = tiny_mist_server(
        TinyEngineThreadParts::load()
            .unwrap()
            .without_backend_batch_rows()
            .start()
            .unwrap(),
    )
    .await
    .unwrap();
    let served = mist_server
        .serve(
            TcpListener::bind("127.0.0.1:0").await.unwrap(),
            move || writeln!(pipe_writer_without_a_reader, "serving"),
            async {},
        )
        .await;

    assert!(
        matches!(
            &served,
            Err(MistServerError::ServingAndEngineThreadFailed {
                serving_failure,
                engine_thread_failure,
            }) if matches!(serving_failure.as_ref(), MistServerError::ServingNotAnnounced(_))
                && matches!(
                    engine_thread_failure.as_ref(),
                    MistServerError::EngineThreadEndedWithFailure(EngineThreadError::InferenceEngineFailed(_))
                )
        ),
        "{served:?}"
    );
}
