use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn convolution_state_declared_in_a_dtype_the_kernels_do_not_store_is_rejected() {
    let tiny = tiny_qwen3_5_architecture();
    let decoder_layout = Qwen3_5Architecture {
        runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes {
            convolution_state: &Bf16Dtype,
            ..tiny.runtime_cache_dtypes
        },
        ..tiny
    }
    .checked_decoder_layout_and_tensor_schemas()
    .unwrap()
    .decoder_layout;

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
        Err(CudaMemoryLayoutError::ConvolutionStateDtypeUnsupported {
            declared_dtype: SafetensorsDtype::Bf16,
            kernel_dtype: SafetensorsDtype::F32,
        })
    );
}
