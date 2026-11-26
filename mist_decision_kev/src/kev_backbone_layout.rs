use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;

use crate::kev_error::KevError;

#[derive(Debug)]
pub struct KevBackboneLayout {
    pub adapted_decoder_layout: DecoderLayout,
}

impl KevBackboneLayout {
    /// # Errors
    ///
    /// Returns [`KevError::DecoderLayoutNotDerivable`] when the backbone architecture has no decoder layout.
    pub fn new(
        architecture: &Qwen3_5Architecture,
        lora_adapter_layout: &LoraAdapterLayout,
    ) -> Result<Self, KevError> {
        architecture
            .checked_adapted_decoder_layout(&|layer_index, tensor| {
                ProjectionAdaptation::LowRank(Box::new(
                    lora_adapter_layout.low_rank_adaptation_of_module(&format!(
                        "base_model.model.layers.{layer_index}.{}",
                        tensor.module_path_in_layer()
                    )),
                ))
            })
            .ok_or(KevError::DecoderLayoutNotDerivable)
            .map(|adapted_decoder_layout| Self {
                adapted_decoder_layout,
            })
    }
}
