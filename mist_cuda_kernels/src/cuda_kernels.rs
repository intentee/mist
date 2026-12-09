use mist_cuda_activation_quantization_kernels::activation_quantization_kernels::ActivationQuantizationKernels;
use mist_cuda_dense_projection_kernels::dense_projection_kernels::DenseProjectionKernels;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels::GatedDeltaRuleKernels;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels::LogitArgmaxKernels;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_paged_attention_kernels::paged_attention_kernels::PagedAttentionKernels;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;
use mist_cuda_routed_experts_kernels::routed_experts_kernels::RoutedExpertsKernels;
use mist_cuda_swiglu_kernels::swiglu_kernels::SwigluKernels;

use crate::cuda_kernels_error::CudaKernelsError;

macro_rules! with_loaded_kernel_families {
    ($device:expr, $loaded:expr, []) => {
        Ok($loaded)
    };
    ($device:expr, $loaded:expr, [$family:ident: $kernels:ty => $not_loaded:path $(, $rest:ident: $rest_kernels:ty => $rest_not_loaded:path)* $(,)?]) => {
        <$kernels>::load($device).map_err($not_loaded).and_then(|$family| {
            with_loaded_kernel_families!($device, $loaded, [$($rest: $rest_kernels => $rest_not_loaded),*])
        })
    };
}

#[derive(Debug)]
pub struct CudaKernels {
    activation_quantization: ActivationQuantizationKernels,
    dense_projection: DenseProjectionKernels,
    device: CudaDevice,
    embedding_lookup: EmbeddingLookupKernels,
    gated_delta_rule: GatedDeltaRuleKernels,
    logit_argmax: LogitArgmaxKernels,
    normalization: NormalizationKernels,
    paged_attention: PagedAttentionKernels,
    quantization_calibration: QuantizationCalibrationKernels,
    routed_experts: RoutedExpertsKernels,
    swiglu: SwigluKernels,
}

impl CudaKernels {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, of a resident thread capacity the device does not report, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: CudaDevice) -> Result<Self, CudaKernelsError> {
        with_loaded_kernel_families!(
            &device,
            Self {
                activation_quantization,
                dense_projection,
                device,
                embedding_lookup,
                gated_delta_rule,
                logit_argmax,
                normalization,
                paged_attention,
                quantization_calibration,
                routed_experts,
                swiglu,
            },
            [
                dense_projection: DenseProjectionKernels => CudaKernelsError::DenseProjectionKernelsNotLoaded,
                activation_quantization: ActivationQuantizationKernels => CudaKernelsError::ActivationQuantizationKernelsNotLoaded,
                embedding_lookup: EmbeddingLookupKernels => CudaKernelsError::EmbeddingLookupKernelsNotLoaded,
                normalization: NormalizationKernels => CudaKernelsError::NormalizationKernelsNotLoaded,
                swiglu: SwigluKernels => CudaKernelsError::SwigluKernelsNotLoaded,
                logit_argmax: LogitArgmaxKernels => CudaKernelsError::LogitArgmaxKernelsNotLoaded,
                quantization_calibration: QuantizationCalibrationKernels => CudaKernelsError::QuantizationCalibrationKernelsNotLoaded,
                paged_attention: PagedAttentionKernels => CudaKernelsError::PagedAttentionKernelsNotLoaded,
                gated_delta_rule: GatedDeltaRuleKernels => CudaKernelsError::GatedDeltaRuleKernelsNotLoaded,
                routed_experts: RoutedExpertsKernels => CudaKernelsError::RoutedExpertsKernelsNotLoaded,
            ]
        )
    }

    #[must_use]
    pub const fn activation_quantization(&self) -> &ActivationQuantizationKernels {
        &self.activation_quantization
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a queued kernel that did not complete.
    pub fn await_queued_kernels(&self) -> Result<(), CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                self.device
                    .synchronize()
                    .map_err(|source| CudaKernelsError::QueuedKernelsNotCompleted { source })
            })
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
    pub const fn normalization(&self) -> &NormalizationKernels {
        &self.normalization
    }

    #[must_use]
    pub const fn paged_attention(&self) -> &PagedAttentionKernels {
        &self.paged_attention
    }

    #[must_use]
    pub const fn quantization_calibration(&self) -> &QuantizationCalibrationKernels {
        &self.quantization_calibration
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
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a module the driver does not unload.
    pub fn unload(self) -> Result<CudaDevice, CudaKernelsError> {
        let Self {
            activation_quantization,
            dense_projection,
            device,
            embedding_lookup,
            gated_delta_rule,
            logit_argmax,
            normalization,
            paged_attention,
            quantization_calibration,
            routed_experts,
            swiglu,
            ..
        } = self;

        [
            dense_projection
                .unload(&device)
                .map_err(CudaKernelsError::DenseProjectionKernelsNotUnloaded),
            activation_quantization
                .unload(&device)
                .map_err(CudaKernelsError::ActivationQuantizationKernelsNotUnloaded),
            embedding_lookup
                .unload(&device)
                .map_err(CudaKernelsError::EmbeddingLookupKernelsNotUnloaded),
            normalization
                .unload(&device)
                .map_err(CudaKernelsError::NormalizationKernelsNotUnloaded),
            swiglu
                .unload(&device)
                .map_err(CudaKernelsError::SwigluKernelsNotUnloaded),
            logit_argmax
                .unload(&device)
                .map_err(CudaKernelsError::LogitArgmaxKernelsNotUnloaded),
            quantization_calibration
                .unload(&device)
                .map_err(CudaKernelsError::QuantizationCalibrationKernelsNotUnloaded),
            paged_attention
                .unload(&device)
                .map_err(CudaKernelsError::PagedAttentionKernelsNotUnloaded),
            gated_delta_rule
                .unload(&device)
                .map_err(CudaKernelsError::GatedDeltaRuleKernelsNotUnloaded),
            routed_experts
                .unload(&device)
                .map_err(CudaKernelsError::RoutedExpertsKernelsNotUnloaded),
        ]
        .into_iter()
        .fold(Ok(()), Result::and)
        .map(|()| device)
    }
}
