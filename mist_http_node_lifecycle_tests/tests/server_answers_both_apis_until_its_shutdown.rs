use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_http_node_lifecycle_tests::tiny_mist_server::tiny_mist_server;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::socket_json_response::SocketJsonResponse;

#[tokio::test]
async fn server_answers_both_apis_until_its_shutdown() {
    let mist_server = tiny_mist_server(tiny_engine_thread().unwrap())
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
    let serving = tokio::spawn(mist_server.serve(listener, || Ok(()), async move {
        drop(shutdown_receiver.await);
    }));
    let health = SocketJsonResponse::get(address, "/v1/health")
        .await
        .unwrap();
    let completion = SocketJsonResponse::post(
        address,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [0],
            "max_tokens": 5,
            "temperature": 0.0
        }),
    )
    .await
    .unwrap();

    shutdown_sender.send(()).unwrap();

    assert_eq!(
        [
            health.field("/readiness"),
            completion.field("/choices/0/text"),
            Some(json!(serving.await.unwrap().is_ok())),
        ],
        [
            Some(json!("ready")),
            Some(json!("hnhrh")),
            Some(json!(true))
        ]
    );
}
