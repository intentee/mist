use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;

use crate::kev_error::KevError;
use crate::kev_model_variant::KevModelVariant;

pub struct KevBackboneLayout {
    pub lora_adapter_layout: LoraAdapterLayout,
    pub decoder_layout: DecoderLayout,
}

impl KevBackboneLayout {
    /// # Errors
    ///
    /// Returns the [`KevError`] of a backbone without a decoder layout, or of an adapter whose targets cannot be derived or are not projections of the decoder.
    pub fn of_variant(variant: &dyn KevModelVariant) -> Result<Self, KevError> {
        let architecture = variant.backbone_architecture();

        variant
            .lora_layout()
            .lora_adapter_layout(architecture)
            .and_then(|lora_adapter_layout| {
                architecture
                    .checked_decoder_layout()
                    .ok_or(KevError::DecoderLayoutNotDerivable)
                    .and_then(|decoder_layout| {
                        lora_adapter_layout
                            .adapted_decoder_layout(decoder_layout)
                            .map_err(KevError::LoraAdapterNotApplicable)
                    })
                    .map(|decoder_layout| Self {
                        lora_adapter_layout,
                        decoder_layout,
                    })
            })
    }
}
