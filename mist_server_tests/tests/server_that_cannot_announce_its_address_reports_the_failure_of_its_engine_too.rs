use std::io;
use std::io::Write;

use tokio::net::TcpListener;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_server::mist_server_error::MistServerError;
use mist_server_tests::tiny_mist_server::tiny_mist_server;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[tokio::test]
async fn server_that_cannot_announce_its_address_reports_the_failure_of_its_engine_too() {
    let (pipe_reader, mut pipe_writer_without_a_reader) = io::pipe().unwrap();
    drop(pipe_reader);
    let (other_pipe_reader, mut other_pipe_writer_without_a_reader) = io::pipe().unwrap();
    drop(other_pipe_reader);
    let expected_serving_failure_message = error_chain_message(&MistServerError::<
        ReferenceBackend,
        LlguidanceTokenConstraintError,
    >::ServingNotAnnounced(
        writeln!(other_pipe_writer_without_a_reader, "serving").unwrap_err(),
    ));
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
            Err(MistServerError::ServingAndEngineShutdownFailed {
                serving_failure_message,
                engine_shutdown_failure,
            }) if *serving_failure_message == expected_serving_failure_message
                && matches!(
                    engine_shutdown_failure.as_ref(),
                    MistServerError::EngineShutdownFailed(EngineThreadError::InferenceEngineFailed(_))
                )
        ),
        "{served:?}"
    );
}
