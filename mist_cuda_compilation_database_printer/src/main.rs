use serde_json::Value;

use mist_cuda_activation_quantization_kernels::constants::ACTIVATION_QUANTIZATION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_cubin_kernel_launcher_tests::constants::FIXTURE_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_dense_projection_kernels::constants::DENSE_PROJECTION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_dfloat11_kernels::constants::DFLOAT11_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_embedding_lookup_kernels::constants::EMBEDDING_LOOKUP_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_gated_delta_rule_kernels::constants::GATED_DELTA_RULE_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_logit_argmax_kernels::constants::LOGIT_ARGMAX_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_logit_sampling_kernels::constants::LOGIT_SAMPLING_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_normalization_kernels::constants::NORMALIZATION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_qwen4_hyper_connection_kernels::constants::QWEN4_HYPER_CONNECTION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_qwen4_moe_kernels::constants::QWEN4_MOE_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_qwen4_mtp_chain_kernels::constants::QWEN4_MTP_CHAIN_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_qwen4_ple_kernels::constants::QWEN4_PLE_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_routed_experts_kernels::constants::ROUTED_EXPERTS_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_swiglu_kernels::constants::SWIGLU_KERNEL_CLANG_COMPILATION_DATABASE;

fn main() -> Result<(), serde_json::Error> {
    [
        DENSE_PROJECTION_KERNEL_CLANG_COMPILATION_DATABASE,
        DFLOAT11_KERNEL_CLANG_COMPILATION_DATABASE,
        GATED_DELTA_RULE_KERNEL_CLANG_COMPILATION_DATABASE,
        QWEN4_HYPER_CONNECTION_KERNEL_CLANG_COMPILATION_DATABASE,
        QWEN4_MOE_KERNEL_CLANG_COMPILATION_DATABASE,
        QWEN4_MTP_CHAIN_KERNEL_CLANG_COMPILATION_DATABASE,
        QWEN4_PLE_KERNEL_CLANG_COMPILATION_DATABASE,
        QWEN4_SPARSE_ATTENTION_KERNEL_CLANG_COMPILATION_DATABASE,
        ROUTED_EXPERTS_KERNEL_CLANG_COMPILATION_DATABASE,
        LOGIT_ARGMAX_KERNEL_CLANG_COMPILATION_DATABASE,
        LOGIT_SAMPLING_KERNEL_CLANG_COMPILATION_DATABASE,
        SWIGLU_KERNEL_CLANG_COMPILATION_DATABASE,
        NORMALIZATION_KERNEL_CLANG_COMPILATION_DATABASE,
        ACTIVATION_QUANTIZATION_KERNEL_CLANG_COMPILATION_DATABASE,
        EMBEDDING_LOOKUP_KERNEL_CLANG_COMPILATION_DATABASE,
        FIXTURE_KERNEL_CLANG_COMPILATION_DATABASE,
    ]
    .into_iter()
    .map(serde_json::from_str::<Vec<Value>>)
    .collect::<Result<Vec<Vec<Value>>, serde_json::Error>>()
    .and_then(|databases| serde_json::to_string_pretty(&databases.concat()))
    .map(|database| print!("{database}"))
}
