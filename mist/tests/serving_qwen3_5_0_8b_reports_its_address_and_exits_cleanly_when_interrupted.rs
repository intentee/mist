use std::io::BufRead;
use std::io::BufReader;
use std::net::TcpListener;
use std::process::Command;
use std::process::Stdio;

use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[test]
fn serving_qwen3_5_0_8b_reports_its_address_and_exits_cleanly_when_interrupted() {
    let served_model_id = Qwen3_5_0_8b::default().served_model_id();
    let address = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let mut server = Command::new(env!("CARGO_BIN_EXE_mist"))
        .args(["serve", served_model_id, &address.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut serving_line = String::new();

    BufReader::new(server.stdout.take().unwrap())
        .read_line(&mut serving_line)
        .unwrap();

    let interrupted = Command::new("kill")
        .args(["-INT", &server.id().to_string()])
        .status()
        .unwrap();

    assert_eq!(
        [
            Some(serving_line),
            interrupted.code().map(|code| code.to_string()),
            server.wait().unwrap().code().map(|code| code.to_string()),
        ],
        [
            Some(format!("mist serves {served_model_id} at {address}\n")),
            Some("0".to_owned()),
            Some("0".to_owned()),
        ]
    );
}
