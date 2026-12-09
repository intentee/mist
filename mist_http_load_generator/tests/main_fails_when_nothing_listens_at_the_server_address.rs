use std::net::Ipv4Addr;
use std::net::TcpListener;
use std::process::Command;

#[test]
fn main_fails_when_nothing_listens_at_the_server_address() {
    let closed_address = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mist_http_load_generator"))
        .args([
            "--address",
            &closed_address.to_string(),
            "--concurrencies",
            "1",
            "--measured-requests-per-unit-of-concurrency",
            "1",
            "--input-tokens",
            "4",
            "--output-tokens",
            "2",
            "--token-id-exclusive-upper-bound",
            "100",
            "--seed",
            "1",
            "openai-completions",
            "--model",
            "unserved-model",
        ])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
}
