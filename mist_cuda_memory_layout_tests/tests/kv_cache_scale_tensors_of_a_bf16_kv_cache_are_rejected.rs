use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;

#[test]
fn kv_cache_scale_tensors_of_a_bf16_kv_cache_are_rejected() {
    let mut decoder_layout = tiny_fp8_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    decoder_layout.attention.kv_cache_dtype = SafetensorsDtype::Bf16;

    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            CudaLayoutScope::WholeModel,
            0
        ),
        Err(CudaMemoryLayoutError::KvCacheScaleTensorsForBf16KvCache {
            key_scale_tensor_name: "layers.3.self_attn.k_scale".to_owned(),
        })
    );
}
