use std::io::Write;
use std::net::SocketAddr;
use std::net::TcpStream;

use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task;

use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_http_node_lifecycle_tests::tiny_byte_level_mist_server::tiny_byte_level_mist_server;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::socket_json_response::SocketJsonResponse;

fn send_http_post_and_disconnect(address: SocketAddr, path: &str, body: &str) {
    let mut stream = TcpStream::connect(address).unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();
}

#[tokio::test]
async fn client_tcp_disconnect_cancels_in_flight_generation() {
    let engine_thread = TinyEngineThreadParts::load_byte_level()
        .and_then(TinyEngineThreadParts::start)
        .unwrap();
    let mist_server = tiny_byte_level_mist_server(engine_thread).await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
    let serving = tokio::spawn(mist_server.serve(listener, || Ok(()), async move {
        drop(shutdown_receiver.await);
    }));
    let _health = SocketJsonResponse::get(address, "/v1/health")
        .await
        .unwrap();

    send_http_post_and_disconnect(
        address,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [u32::from(b'h'), u32::from(b'i')],
            "max_generated_token_count": 64,
            "stop_token_ids": [],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        })
        .to_string(),
    );
    send_http_post_and_disconnect(
        address,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 64,
            "temperature": 0.0,
            "stream": false,
            "thinking": "disabled"
        })
        .to_string(),
    );
    send_http_post_and_disconnect(
        address,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 64,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        })
        .to_string(),
    );

    let mut occupancy = SocketJsonResponse::get(address, "/v1/occupancy")
        .await
        .unwrap();

    for _ in 0..100 {
        if occupancy.field("/admitted_generations") == Some(json!(0))
            && occupancy.field("/queued_requests") == Some(json!(0))
        {
            break;
        }
        task::yield_now().await;
        occupancy = SocketJsonResponse::get(address, "/v1/occupancy")
            .await
            .unwrap();
    }

    shutdown_sender.send(()).unwrap();

    assert_eq!(
        [
            occupancy.field("/admitted_generations"),
            occupancy.field("/queued_requests"),
            Some(json!(serving.await.unwrap().is_ok())),
        ],
        [Some(json!(0)), Some(json!(0)), Some(json!(true))]
    );
}
