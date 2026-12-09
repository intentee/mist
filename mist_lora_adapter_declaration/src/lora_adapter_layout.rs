use std::num::NonZeroU32;

use mist_dtype::dtype::Dtype;
use mist_transformer_decoder_tensor_inventory::low_rank_adaptation::LowRankAdaptation;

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
    pub fn low_rank_adaptation_of_module(&self, adapter_module_name: &str) -> LowRankAdaptation {
        LowRankAdaptation {
            down_tensor_name: format!("{adapter_module_name}.lora_A.weight"),
            up_tensor_name: format!("{adapter_module_name}.lora_B.weight"),
            rank: self.rank,
            scale: self.scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_transformer_decoder_tensor_inventory::low_rank_adaptation::LowRankAdaptation;

    use super::LoraAdapterLayout;

    #[test]
    fn lora_adapter_layout_scales_by_alpha_over_rank() {
        assert_eq!(
            LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype).scale,
            2.0
        );
    }

    #[test]
    fn low_rank_adaptation_of_a_module_names_its_factors_after_the_module() {
        let LowRankAdaptation {
            down_tensor_name,
            up_tensor_name,
            ..
        } = LoraAdapterLayout::new(NonZeroU32::MIN, 1.0, &F32Dtype)
            .low_rank_adaptation_of_module("layers.0.mlp.gate_proj");

        assert_eq!(
            [down_tensor_name, up_tensor_name],
            [
                "layers.0.mlp.gate_proj.lora_A.weight",
                "layers.0.mlp.gate_proj.lora_B.weight"
            ]
        );
    }
}
