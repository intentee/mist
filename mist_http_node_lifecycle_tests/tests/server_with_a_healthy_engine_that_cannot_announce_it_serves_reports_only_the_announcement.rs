use std::io;
use std::io::Write;

use tokio::net::TcpListener;

use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_http_node_lifecycle_tests::tiny_mist_server::tiny_mist_server;

#[tokio::test]
async fn server_with_a_healthy_engine_that_cannot_announce_it_serves_reports_only_the_announcement()
{
    let (pipe_reader, mut pipe_writer_without_a_reader) = io::pipe().unwrap();
    drop(pipe_reader);
    let mist_server = tiny_mist_server(tiny_engine_thread().unwrap())
        .await
        .unwrap();

    assert!(matches!(
        mist_server
            .serve(
                TcpListener::bind("127.0.0.1:0").await.unwrap(),
                move || writeln!(pipe_writer_without_a_reader, "serving"),
                async {}
            )
            .await,
        Err(MistServerError::ServingNotAnnounced(_))
    ));
}
