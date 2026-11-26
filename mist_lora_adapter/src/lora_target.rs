use std::num::NonZeroUsize;

use mist_decoder_layout::projection_shape::ProjectionShape;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoraTarget {
    pub adapter_module_name: String,
    pub base_tensor_name: String,
    pub input_features: NonZeroUsize,
    pub output_features: NonZeroUsize,
}

impl LoraTarget {
    #[must_use]
    pub fn lora_a_tensor_name(&self) -> String {
        format!("{}.lora_A.weight", self.adapter_module_name)
    }

    #[must_use]
    pub fn lora_b_tensor_name(&self) -> String {
        format!("{}.lora_B.weight", self.adapter_module_name)
    }

    #[must_use]
    pub fn matches_shape(
        &self,
        ProjectionShape {
            input_width,
            output_width,
        }: ProjectionShape,
    ) -> bool {
        usize::try_from(input_width.get()).ok() == Some(self.input_features.get())
            && usize::try_from(output_width.get()).ok() == Some(self.output_features.get())
    }
}
