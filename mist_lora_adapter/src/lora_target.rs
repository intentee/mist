use std::num::NonZeroUsize;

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
}
