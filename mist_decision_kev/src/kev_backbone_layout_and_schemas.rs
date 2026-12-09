use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;

use crate::kev_error::KevError;

#[derive(Debug)]
pub struct KevBackboneLayoutAndSchemas {
    pub adapted_decoder_layout: DecoderLayout,
    pub backbone_tensor_schemas: ConsumedAndIgnoredTensorSchemas,
}

impl KevBackboneLayoutAndSchemas {
    /// # Errors
    ///
    /// Returns [`KevError::BackboneLayoutAndSchemasNotDerivable`] when the backbone architecture has no decoder layout and tensor schemas.
    pub fn new(
        architecture: &Qwen3_5Architecture,
        lora_adapter_layout: &LoraAdapterLayout,
    ) -> Result<Self, KevError> {
        architecture
            .adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
                ProjectionAdaptation::LowRank(Box::new(
                    lora_adapter_layout.low_rank_adaptation_of_module(&format!(
                        "base_model.model.layers.{layer_index}.{}",
                        tensor.module_path_in_layer()
                    )),
                ))
            })
            .map_err(KevError::BackboneLayoutAndSchemasNotDerivable)
            .map(
                |DecoderLayoutAndTensorSchemas {
                     decoder_layout,
                     tensor_schemas,
                 }| Self {
                    adapted_decoder_layout: decoder_layout,
                    backbone_tensor_schemas: tensor_schemas,
                },
            )
    }
}
