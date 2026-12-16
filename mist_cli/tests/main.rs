mod chat_prompt;
mod decision_eval_smoke;
mod llguidance_token_constraint;
mod main_exits_with_failure_when_fetching_from_a_hub_nothing_listens_on;
mod mist_fetch;
#[cfg(feature = "cuda")]
mod qwen4_benchmark_accuracy;
#[cfg(feature = "cuda")]
mod qwen4_bf16_reference_logit_fidelity;
mod qwen4_checkpoint_schema;
#[cfg(feature = "cuda")]
mod qwen4_decision_benchmark;
#[cfg(feature = "cuda")]
mod qwen4_runtime_invariance;
#[cfg(feature = "cuda")]
mod qwen4_served_endpoints;
#[cfg(feature = "cuda")]
mod qwen4_thinking_stability;
mod qwen_chat_prompt_renderer;
mod token_byte_table;
mod tokenizer;

#[cfg(feature = "cuda")]
use std::io;
#[cfg(feature = "cuda")]
use std::io::BufRead;
#[cfg(feature = "cuda")]
use std::io::BufReader;
#[cfg(feature = "cuda")]
use std::os::unix::net::UnixDatagram;
#[cfg(feature = "cuda")]
use std::process::Command;
use std::process::ExitCode;
#[cfg(feature = "cuda")]
use std::process::Stdio;
#[cfg(feature = "cuda")]
use std::time::Duration;
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use serde_json::Value;
#[cfg(feature = "cuda")]
use tempfile::TempDir;
#[cfg(feature = "cuda")]
use tokio::runtime::Builder;

#[cfg(feature = "cuda")]
use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;
#[cfg(feature = "cuda")]
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_end_to_end_check_harness::model_trial::ModelTrial;
use mist_end_to_end_check_harness::model_trials_harness::ModelTrialsHarness;
use mist_error_chain_message::error_chain_message::error_chain_message;
#[cfg(feature = "cuda")]
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;
#[cfg(feature = "cuda")]
use mist_systemd_notify::constants::NOTIFY_SOCKET_ENVIRONMENT_VARIABLE;
#[cfg(feature = "cuda")]
use mist_systemd_notify::constants::READY_PAYLOAD;
#[cfg(feature = "cuda")]
use mist_systemd_notify::constants::STOPPING_PAYLOAD;

#[cfg(feature = "cuda")]
fn run_main_signal_check() -> ExitCode {
    match verify_mist_serve_fast_fail_impossible_active_slots()
        .and_then(|()| verify_mist_serve_main_and_sigterm())
    {
        Ok(()) => {
            println!("{SERVED_MODEL_ID}: mist serve fast-fail + main + SIGTERM ok");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "cuda")]
fn verify_mist_serve_fast_fail_impossible_active_slots() -> Result<(), String> {
    let start = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_mist"))
        .args([
            "serve",
            SERVED_MODEL_ID,
            "--active-slots",
            "200",
            "--listen",
            "127.0.0.1:0",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| format!("failed spawning fast-fail mist serve: {error}"))?;
    let elapsed = start.elapsed();
    if output.status.success() {
        return Err("mist serve --active-slots 200 unexpectedly succeeded".to_owned());
    }
    if elapsed > Duration::from_secs(10) {
        return Err(format!(
            "mist serve --active-slots 200 failed too slowly ({elapsed:?}); must reject before loading weights"
        ));
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.contains("200") || !stderr.contains("ActiveSlotsExceedPhysicalCapacity") {
        return Err(format!(
            "mist serve --active-slots 200 stderr missing physical-capacity diagnostic: {stderr:?}"
        ));
    }
    CudaDevice::verify_only_visible_released()
        .map_err(|error| format!("CUDA device not released after fast-fail rejection: {error}"))
}

#[cfg(feature = "cuda")]
fn verify_mist_serve_main_and_sigterm() -> Result<(), String> {
    let notify_directory =
        TempDir::new().map_err(|error| format!("failed creating notify temp dir: {error}"))?;
    let notify_socket_path = notify_directory.path().join("notify.sock");
    let notify_receiver = UnixDatagram::bind(&notify_socket_path)
        .map_err(|error| format!("failed binding notify socket: {error}"))?;
    notify_receiver
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|error| format!("failed setting notify socket timeout: {error}"))?;

    let mut child = Command::new(env!("CARGO_BIN_EXE_mist"))
        .args(["serve", SERVED_MODEL_ID, "--listen", "127.0.0.1:0"])
        .env(NOTIFY_SOCKET_ENVIRONMENT_VARIABLE, &notify_socket_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| format!("failed to spawn mist serve: {error}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "mist serve stdout not captured".to_owned())?;
    let mut reader = BufReader::new(stdout);
    let mut loads_line = String::new();
    reader
        .read_line(&mut loads_line)
        .map_err(|error| format!("failed reading loads announcement: {error}"))?;
    let expected_loads = MistCommandAnnouncement::Loads {
        served_model_id: SERVED_MODEL_ID,
    }
    .to_string();
    if loads_line.trim() != expected_loads {
        let _: Result<(), io::Error> = child.kill();
        return Err(format!(
            "unexpected loads announcement: expected {expected_loads:?}, got {loads_line:?}"
        ));
    }

    let mut serves_line = String::new();
    reader
        .read_line(&mut serves_line)
        .map_err(|error| format!("failed reading serves announcement: {error}"))?;
    let address = MistCommandAnnouncement::served_address(serves_line.trim(), SERVED_MODEL_ID)
        .map_err(|error| format!("invalid serves announcement {serves_line:?}: {error}"))?;

    let mut ready_buffer = [0_u8; 32];
    let ready_len = notify_receiver
        .recv(&mut ready_buffer)
        .map_err(|error| format!("failed receiving READY=1 datagram: {error}"))?;
    if ready_buffer.get(..ready_len) != Some(READY_PAYLOAD) {
        let _: Result<(), io::Error> = child.kill();
        return Err(format!(
            "unexpected READY datagram: {:?}",
            ready_buffer.get(..ready_len)
        ));
    }

    let health = Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("runtime error: {error}"))?
        .block_on(SocketJsonResponse::get(address, "/v1/health"))
        .map_err(|error| {
            let status = child.try_wait();
            let _: Result<(), io::Error> = child.kill();
            format!("GET /v1/health failed: {error} (child status: {status:?})")
        })?;
    if !health.status.is_success()
        || health.field("/readiness") != Some(Value::String("ready".to_owned()))
    {
        let _: Result<(), io::Error> = child.kill();
        return Err(format!("unexpected health response: {health:?}"));
    }

    let term_status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .map_err(|error| format!("failed sending SIGTERM: {error}"))?;
    if !term_status.success() {
        let _: Result<(), io::Error> = child.kill();
        return Err(format!("kill -TERM exited with {term_status}"));
    }

    let mut stopping_buffer = [0_u8; 32];
    let stopping_len = notify_receiver
        .recv(&mut stopping_buffer)
        .map_err(|error| format!("failed receiving STOPPING=1 datagram: {error}"))?;
    if stopping_buffer.get(..stopping_len) != Some(STOPPING_PAYLOAD) {
        let _: Result<(), io::Error> = child.kill();
        return Err(format!(
            "unexpected STOPPING datagram: {:?}",
            stopping_buffer.get(..stopping_len)
        ));
    }

    let exit_status = child
        .wait()
        .map_err(|error| format!("failed waiting for mist serve: {error}"))?;
    if !exit_status.success() {
        return Err(format!(
            "mist serve did not exit cleanly on SIGTERM: {exit_status}"
        ));
    }
    CudaDevice::verify_only_visible_released()
        .map_err(|error| format!("CUDA device not released after mist serve SIGTERM: {error}"))
}

fn main() -> ExitCode {
    let harness_exit = ModelTrialsHarness {
        served_model_id: SERVED_MODEL_ID,
        repository_pin: qwen4_nvfp4_repository_pin(),
    }
    .run(inventory::iter::<ModelTrial>)
    .map_or_else(
        |error| {
            eprintln!("{}", error_chain_message(&error));

            ExitCode::FAILURE
        },
        |()| ExitCode::SUCCESS,
    );

    #[cfg(feature = "cuda")]
    if harness_exit == ExitCode::SUCCESS {
        return run_main_signal_check();
    }

    harness_exit
}
