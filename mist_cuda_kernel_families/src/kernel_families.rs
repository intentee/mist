use mist_cuda_activation_quantization_kernels::activation_quantization_kernels::ActivationQuantizationKernels;
use mist_cuda_dense_projection_kernels::dense_projection_kernels::DenseProjectionKernels;
use mist_cuda_dfloat11_kernels::dfloat11_kernels::Dfloat11Kernels;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels::GatedDeltaRuleKernels;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels::LogitArgmaxKernels;
use mist_cuda_logit_sampling_kernels::logit_sampling_kernels::LogitSamplingKernels;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels::Qwen4HyperConnectionKernels;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_kernels::Qwen4MoeKernels;
use mist_cuda_qwen4_mtp_chain_kernels::qwen4_mtp_chain_kernels::Qwen4MtpChainKernels;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels::Qwen4PleKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_routed_experts_kernels::routed_experts_kernels::RoutedExpertsKernels;
use mist_cuda_swiglu_kernels::swiglu_kernels::SwigluKernels;

use crate::kernel_families_error::KernelFamiliesError;

macro_rules! load_kernel_families {
    ($device:expr, $loaded:expr, []) => {
        Ok($loaded)
    };
    ($device:expr, $loaded:expr, [$family:ident: $kernels:ty => $not_loaded:path $(, $rest:ident: $rest_kernels:ty => $rest_not_loaded:path)* $(,)?]) => {
        <$kernels>::load($device).map_err($not_loaded).and_then(|$family| {
            load_kernel_families!($device, $loaded, [$($rest: $rest_kernels => $rest_not_loaded),*])
        })
    };
}

#[derive(Debug)]
pub struct KernelFamilies {
    activation_quantization: ActivationQuantizationKernels,
    dense_projection: DenseProjectionKernels,
    device: CudaDevice,
    dfloat11: Dfloat11Kernels,
    embedding_lookup: EmbeddingLookupKernels,
    gated_delta_rule: GatedDeltaRuleKernels,
    logit_argmax: LogitArgmaxKernels,
    logit_sampling: LogitSamplingKernels,
    normalization: NormalizationKernels,
    qwen4_hyper_connection: Qwen4HyperConnectionKernels,
    qwen4_moe: Qwen4MoeKernels,
    qwen4_mtp_chain: Qwen4MtpChainKernels,
    qwen4_ple: Qwen4PleKernels,
    qwen4_sparse_attention: Qwen4SparseAttentionKernels,
    routed_experts: RoutedExpertsKernels,
    swiglu: SwigluKernels,
}

impl KernelFamilies {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesError`] of a context that cannot be made current, of a resident thread capacity the device does not report, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: CudaDevice) -> Result<Self, KernelFamiliesError> {
        load_kernel_families!(
            &device,
            Self {
                activation_quantization,
                dense_projection,
                device,
                dfloat11,
                embedding_lookup,
                gated_delta_rule,
                logit_argmax,
                logit_sampling,
                normalization,
                qwen4_hyper_connection,
                qwen4_moe,
                qwen4_mtp_chain,
                qwen4_ple,
                qwen4_sparse_attention,
                routed_experts,
                swiglu,
            },
            [
                dense_projection: DenseProjectionKernels => KernelFamiliesError::DenseProjectionKernelsNotLoaded,
                dfloat11: Dfloat11Kernels => KernelFamiliesError::Dfloat11KernelsNotLoaded,
                activation_quantization: ActivationQuantizationKernels => KernelFamiliesError::ActivationQuantizationKernelsNotLoaded,
                embedding_lookup: EmbeddingLookupKernels => KernelFamiliesError::EmbeddingLookupKernelsNotLoaded,
                normalization: NormalizationKernels => KernelFamiliesError::NormalizationKernelsNotLoaded,
                swiglu: SwigluKernels => KernelFamiliesError::SwigluKernelsNotLoaded,
                logit_argmax: LogitArgmaxKernels => KernelFamiliesError::LogitArgmaxKernelsNotLoaded,
                logit_sampling: LogitSamplingKernels => KernelFamiliesError::LogitSamplingKernelsNotLoaded,
                gated_delta_rule: GatedDeltaRuleKernels => KernelFamiliesError::GatedDeltaRuleKernelsNotLoaded,
                routed_experts: RoutedExpertsKernels => KernelFamiliesError::RoutedExpertsKernelsNotLoaded,
                qwen4_hyper_connection: Qwen4HyperConnectionKernels => KernelFamiliesError::Qwen4HyperConnectionKernelsNotLoaded,
                qwen4_moe: Qwen4MoeKernels => KernelFamiliesError::Qwen4MoeKernelsNotLoaded,
                qwen4_mtp_chain: Qwen4MtpChainKernels => KernelFamiliesError::Qwen4MtpChainKernelsNotLoaded,
                qwen4_ple: Qwen4PleKernels => KernelFamiliesError::Qwen4PleKernelsNotLoaded,
                qwen4_sparse_attention: Qwen4SparseAttentionKernels => KernelFamiliesError::Qwen4SparseAttentionKernelsNotLoaded,
            ]
        )
    }

    #[must_use]
    pub const fn activation_quantization(&self) -> &ActivationQuantizationKernels {
        &self.activation_quantization
    }

    #[must_use]
    pub const fn dense_projection(&self) -> &DenseProjectionKernels {
        &self.dense_projection
    }

    #[must_use]
    pub const fn device(&self) -> &CudaDevice {
        &self.device
    }

    #[must_use]
    pub const fn dfloat11(&self) -> &Dfloat11Kernels {
        &self.dfloat11
    }

    #[must_use]
    pub const fn embedding_lookup(&self) -> &EmbeddingLookupKernels {
        &self.embedding_lookup
    }

    #[must_use]
    pub const fn gated_delta_rule(&self) -> &GatedDeltaRuleKernels {
        &self.gated_delta_rule
    }

    #[must_use]
    pub const fn logit_argmax(&self) -> &LogitArgmaxKernels {
        &self.logit_argmax
    }

    #[must_use]
    pub const fn logit_sampling(&self) -> &LogitSamplingKernels {
        &self.logit_sampling
    }

    #[must_use]
    pub const fn normalization(&self) -> &NormalizationKernels {
        &self.normalization
    }

    #[must_use]
    pub const fn qwen4_hyper_connection(&self) -> &Qwen4HyperConnectionKernels {
        &self.qwen4_hyper_connection
    }

    #[must_use]
    pub const fn qwen4_moe(&self) -> &Qwen4MoeKernels {
        &self.qwen4_moe
    }

    #[must_use]
    pub const fn qwen4_mtp_chain(&self) -> &Qwen4MtpChainKernels {
        &self.qwen4_mtp_chain
    }

    #[must_use]
    pub const fn qwen4_ple(&self) -> &Qwen4PleKernels {
        &self.qwen4_ple
    }

    #[must_use]
    pub const fn qwen4_sparse_attention(&self) -> &Qwen4SparseAttentionKernels {
        &self.qwen4_sparse_attention
    }

    #[must_use]
    pub const fn routed_experts(&self) -> &RoutedExpertsKernels {
        &self.routed_experts
    }

    #[must_use]
    pub const fn swiglu(&self) -> &SwigluKernels {
        &self.swiglu
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesError`] of a context that cannot be made current or of a module the driver does not unload.
    pub fn unload(self) -> Result<CudaDevice, KernelFamiliesError> {
        let Self {
            activation_quantization,
            dense_projection,
            device,
            dfloat11,
            embedding_lookup,
            gated_delta_rule,
            logit_argmax,
            logit_sampling,
            normalization,
            qwen4_hyper_connection,
            qwen4_moe,
            qwen4_mtp_chain,
            qwen4_ple,
            qwen4_sparse_attention,
            routed_experts,
            swiglu,
            ..
        } = self;

        [
            dense_projection
                .unload(&device)
                .map_err(KernelFamiliesError::DenseProjectionKernelsNotUnloaded),
            dfloat11
                .unload(&device)
                .map_err(KernelFamiliesError::Dfloat11KernelsNotUnloaded),
            activation_quantization
                .unload(&device)
                .map_err(KernelFamiliesError::ActivationQuantizationKernelsNotUnloaded),
            embedding_lookup
                .unload(&device)
                .map_err(KernelFamiliesError::EmbeddingLookupKernelsNotUnloaded),
            normalization
                .unload(&device)
                .map_err(KernelFamiliesError::NormalizationKernelsNotUnloaded),
            swiglu
                .unload(&device)
                .map_err(KernelFamiliesError::SwigluKernelsNotUnloaded),
            logit_argmax
                .unload(&device)
                .map_err(KernelFamiliesError::LogitArgmaxKernelsNotUnloaded),
            logit_sampling
                .unload(&device)
                .map_err(KernelFamiliesError::LogitSamplingKernelsNotUnloaded),
            gated_delta_rule
                .unload(&device)
                .map_err(KernelFamiliesError::GatedDeltaRuleKernelsNotUnloaded),
            routed_experts
                .unload(&device)
                .map_err(KernelFamiliesError::RoutedExpertsKernelsNotUnloaded),
            qwen4_hyper_connection
                .unload(&device)
                .map_err(KernelFamiliesError::Qwen4HyperConnectionKernelsNotUnloaded),
            qwen4_moe
                .unload(&device)
                .map_err(KernelFamiliesError::Qwen4MoeKernelsNotUnloaded),
            qwen4_mtp_chain
                .unload(&device)
                .map_err(KernelFamiliesError::Qwen4MtpChainKernelsNotUnloaded),
            qwen4_ple
                .unload(&device)
                .map_err(KernelFamiliesError::Qwen4PleKernelsNotUnloaded),
            qwen4_sparse_attention
                .unload(&device)
                .map_err(KernelFamiliesError::Qwen4SparseAttentionKernelsNotUnloaded),
        ]
        .into_iter()
        .fold(Ok(()), Result::and)
        .map(|()| device)
    }
}
