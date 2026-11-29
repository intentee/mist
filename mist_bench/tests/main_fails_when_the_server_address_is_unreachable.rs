use std::net::Ipv4Addr;
use std::net::TcpListener;
use std::process::Command;

#[test]
fn main_fails_when_the_server_address_is_unreachable() {
    let closed_address = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .unwrap()
        .local_addr()
        .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mist_bench"))
        .args([
            "--address",
            &closed_address.to_string(),
            "--model",
            "unreachable-model",
            "--concurrencies",
            "1",
            "--rounds",
            "1",
            "--input-tokens",
            "4",
            "--output-tokens",
            "2",
            "--token-id-limit",
            "100",
            "--seed",
            "1",
            "open-ai-completions",
        ])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
}
