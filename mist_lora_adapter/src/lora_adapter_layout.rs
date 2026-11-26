use std::num::NonZeroU32;

use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_dtype::dtype::Dtype;

#[derive(Clone, Copy, Debug)]
pub struct LoraAdapterLayout {
    pub rank: NonZeroU32,
    pub scale: f64,
    pub dtype: &'static dyn Dtype,
}

impl LoraAdapterLayout {
    #[must_use]
    pub fn new(rank: NonZeroU32, alpha: f64, dtype: &'static dyn Dtype) -> Self {
        Self {
            rank,
            scale: alpha / f64::from(rank.get()),
            dtype,
        }
    }

    #[must_use]
    pub fn adaptation_of_module(&self, adapter_module_name: &str) -> ProjectionAdaptation {
        ProjectionAdaptation::LowRank(Box::new(LowRankAdaptation {
            down_tensor_name: format!("{adapter_module_name}.lora_A.weight"),
            up_tensor_name: format!("{adapter_module_name}.lora_B.weight"),
            rank: self.rank,
            scale: self.scale,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
    use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
    use mist_dtype_f32::f32_dtype::F32Dtype;

    use super::LoraAdapterLayout;

    #[test]
    fn adaptation_of_a_module_names_its_two_factors_and_scales_by_alpha_over_rank() {
        assert_eq!(
            LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype)
                .adaptation_of_module("layers.0.mlp.gate_proj"),
            ProjectionAdaptation::LowRank(Box::new(LowRankAdaptation {
                down_tensor_name: "layers.0.mlp.gate_proj.lora_A.weight".to_owned(),
                up_tensor_name: "layers.0.mlp.gate_proj.lora_B.weight".to_owned(),
                rank: NonZeroU32::MIN.saturating_add(1),
                scale: 2.0,
            }))
        );
    }
}
