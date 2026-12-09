use mist_end_to_end_check_harness::loading_mist_serve_process::LoadingMistServeProcess;
use mist_end_to_end_check_harness::mist_serve_process::MistServeProcess;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[model_trial(models = [Qwen3_5_0_8b], fixture = MistServeProcess)]
async fn mist_serve_exits_successfully_when_interrupted(mist_serve_process: MistServeProcess) {
    let exit_status = mist_serve_process.interrupt_and_wait().await;

    assert!(
        matches!(&exit_status, Ok(exit_status) if exit_status.code() == Some(0)),
        "{exit_status:?}"
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = LoadingMistServeProcess)]
async fn mist_serve_exits_successfully_when_interrupted_while_loading(
    loading_mist_serve_process: LoadingMistServeProcess,
) {
    let exit_status = loading_mist_serve_process.interrupt_and_wait().await;

    assert!(
        matches!(&exit_status, Ok(exit_status) if exit_status.code() == Some(0)),
        "{exit_status:?}"
    );
}
