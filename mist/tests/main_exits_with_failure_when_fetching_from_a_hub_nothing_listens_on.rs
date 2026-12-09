use std::net::TcpListener;
use std::process::Command;

use tempfile::TempDir;

use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn main_exits_with_failure_when_fetching_from_a_hub_nothing_listens_on(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let status = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .and_then(|address_nothing_listens_on| {
            TempDir::new().and_then(|empty_cache| {
                Command::new(env!("CARGO_BIN_EXE_mist"))
                    .args(["fetch", served_model_id])
                    .env(
                        "HF_ENDPOINT",
                        format!("http://{address_nothing_listens_on}"),
                    )
                    .env("HF_HUB_CACHE", empty_cache.path())
                    .status()
            })
        });

    assert!(
        matches!(&status, Ok(status) if status.code() == Some(1)),
        "{status:?}"
    );
}
