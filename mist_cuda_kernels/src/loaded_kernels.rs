use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::loaded_kernel::LoadedKernel;

#[derive(Debug)]
pub struct LoadedKernels {
    add_elements: LoadedKernel,
    attend_heads: LoadedKernel,
    causal_convolve_channels: LoadedKernel,
    f32_weight_logit_rows: LoadedKernel,
    gated_delta_rule_heads: LoadedKernel,
    gated_rms_norm_rows: LoadedKernel,
    gather_embedding_rows: LoadedKernel,
    gather_f32_embedding_rows: LoadedKernel,
    l2_normalize_rows: LoadedKernel,
    linear_rows: LoadedKernel,
    logit_rows: LoadedKernel,
    low_rank_updated_linear_rows: LoadedKernel,
    rms_norm_rows: LoadedKernel,
    rotate_heads: LoadedKernel,
    sigmoid_gate_elements: LoadedKernel,
    swiglu_elements: LoadedKernel,
    write_key_value_slots: LoadedKernel,
}

impl LoadedKernels {
    pub fn load(
        load_kernel: impl Fn(CudaKernel) -> Result<LoadedKernel, CudaKernelsError>,
    ) -> Result<Self, CudaKernelsError> {
        Ok(Self {
            add_elements: load_kernel(CudaKernel::AddElements)?,
            attend_heads: load_kernel(CudaKernel::AttendHeads)?,
            causal_convolve_channels: load_kernel(CudaKernel::CausalConvolveChannels)?,
            f32_weight_logit_rows: load_kernel(CudaKernel::F32WeightLogitRows)?,
            gated_delta_rule_heads: load_kernel(CudaKernel::GatedDeltaRuleHeads)?,
            gated_rms_norm_rows: load_kernel(CudaKernel::GatedRmsNormRows)?,
            gather_embedding_rows: load_kernel(CudaKernel::GatherEmbeddingRows)?,
            gather_f32_embedding_rows: load_kernel(CudaKernel::GatherF32EmbeddingRows)?,
            l2_normalize_rows: load_kernel(CudaKernel::L2NormalizeRows)?,
            linear_rows: load_kernel(CudaKernel::LinearRows)?,
            logit_rows: load_kernel(CudaKernel::LogitRows)?,
            low_rank_updated_linear_rows: load_kernel(CudaKernel::LowRankUpdatedLinearRows)?,
            rms_norm_rows: load_kernel(CudaKernel::RmsNormRows)?,
            rotate_heads: load_kernel(CudaKernel::RotateHeads)?,
            sigmoid_gate_elements: load_kernel(CudaKernel::SigmoidGateElements)?,
            swiglu_elements: load_kernel(CudaKernel::SwigluElements)?,
            write_key_value_slots: load_kernel(CudaKernel::WriteKeyValueSlots)?,
        })
    }

    pub const fn kernel(&self, kernel: CudaKernel) -> &LoadedKernel {
        match kernel {
            CudaKernel::AddElements => &self.add_elements,
            CudaKernel::AttendHeads => &self.attend_heads,
            CudaKernel::CausalConvolveChannels => &self.causal_convolve_channels,
            CudaKernel::F32WeightLogitRows => &self.f32_weight_logit_rows,
            CudaKernel::GatedDeltaRuleHeads => &self.gated_delta_rule_heads,
            CudaKernel::GatedRmsNormRows => &self.gated_rms_norm_rows,
            CudaKernel::GatherEmbeddingRows => &self.gather_embedding_rows,
            CudaKernel::GatherF32EmbeddingRows => &self.gather_f32_embedding_rows,
            CudaKernel::L2NormalizeRows => &self.l2_normalize_rows,
            CudaKernel::LinearRows => &self.linear_rows,
            CudaKernel::LogitRows => &self.logit_rows,
            CudaKernel::LowRankUpdatedLinearRows => &self.low_rank_updated_linear_rows,
            CudaKernel::RmsNormRows => &self.rms_norm_rows,
            CudaKernel::RotateHeads => &self.rotate_heads,
            CudaKernel::SigmoidGateElements => &self.sigmoid_gate_elements,
            CudaKernel::SwigluElements => &self.swiglu_elements,
            CudaKernel::WriteKeyValueSlots => &self.write_key_value_slots,
        }
    }
}
