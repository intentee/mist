use mist_dtype::dtype::Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use crate::constants::UNQUANTIZED_PROJECTION_PARAMETER_NAME;
use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use crate::qwen3_5_layer_stack::Qwen3_5LayerStack;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5LayerModules<'layout> {
    pub checkpoint_layout: &'layout Qwen3_5CheckpointLayout,
    pub stack: Qwen3_5LayerStack,
    pub layer_index: usize,
    pub unquantized_projection_dtype: &'static dyn Dtype,
}

impl Qwen3_5LayerModules<'_> {
    /// # Errors
    ///
    /// Returns [`Qwen3_5ArchitectureError::DecoderLayoutInvalid`] for a projection whose tensor schemas cannot be derived.
    pub fn consumed_schema_entries_of_projections(
        &self,
        projections: &[&ProjectionLayout],
    ) -> Result<Vec<TensorSchemaEntry>, Qwen3_5ArchitectureError> {
        projections
            .iter()
            .map(|projection| {
                projection
                    .consumed_schema_entries(self.unquantized_projection_dtype)
                    .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
            })
            .collect::<Result<Vec<Vec<TensorSchemaEntry>>, Qwen3_5ArchitectureError>>()
            .map(|entries_of_each_projection| {
                entries_of_each_projection.into_iter().flatten().collect()
            })
    }

    #[must_use]
    pub fn module_name(&self, module_path_in_layer: &str) -> String {
        self.checkpoint_layout
            .layer_module_name(self.stack, self.layer_index, module_path_in_layer)
    }

    pub fn projection_weights(
        &self,
        module_path_in_layer: &str,
        format: ProjectionFormat,
        adaptation: impl FnOnce() -> ProjectionAdaptation,
    ) -> ProjectionWeights {
        match format {
            ProjectionFormat::Fp8E4m3PerOutputChannel => {
                ProjectionWeights::Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights::of_module(
                    self.module_name(module_path_in_layer),
                ))
            }
            ProjectionFormat::Nvfp4(weight_global_scale_form) => {
                ProjectionWeights::Nvfp4(Nvfp4ProjectionWeights::of_module(
                    self.module_name(module_path_in_layer),
                    weight_global_scale_form,
                ))
            }
            ProjectionFormat::Unquantized => {
                ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                    tensor_name: self.unquantized_tensor_name(module_path_in_layer),
                    adaptation: adaptation(),
                })
            }
        }
    }

    #[must_use]
    pub fn unquantized_tensor_name(&self, module_path_in_layer: &str) -> String {
        format!(
            "{}.{UNQUANTIZED_PROJECTION_PARAMETER_NAME}",
            self.module_name(module_path_in_layer)
        )
    }
}
