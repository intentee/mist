use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_decoder_layout::unquantized_projection_weights::UnquantizedProjectionWeights;
use mist_dtype::dtype::Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::constants::UNQUANTIZED_PROJECTION_PARAMETER_NAME;
use crate::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use crate::qwen3_5_layer_stack::Qwen3_5LayerStack;
use crate::qwen3_5_schema_entries::Qwen3_5SchemaEntries;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5LayerModules<'layout> {
    pub checkpoint_layout: &'layout Qwen3_5CheckpointLayout,
    pub stack: Qwen3_5LayerStack,
    pub layer_index: usize,
    pub unquantized_projection_dtype: &'static dyn Dtype,
}

impl Qwen3_5LayerModules<'_> {
    #[must_use]
    pub fn checked_projection_schema_entries(
        &self,
        module_path_in_layer: &str,
        format: ProjectionFormat,
        output_width: u64,
        input_width: u64,
    ) -> Option<Qwen3_5SchemaEntries> {
        match format {
            ProjectionFormat::Nvfp4 => {
                let weights = self.nvfp4_weights(module_path_in_layer);

                weights
                    .checked_consumed_schema_entries(output_width, input_width)
                    .map(|consumed| Qwen3_5SchemaEntries {
                        consumed: consumed.into(),
                        ignored: vec![weights.ignored_schema_entry()],
                    })
            }
            ProjectionFormat::Unquantized => Some(Qwen3_5SchemaEntries::consumed(vec![
                TensorSchemaEntry::new(
                    self.unquantized_tensor_name(module_path_in_layer),
                    vec![output_width, input_width],
                    self.unquantized_projection_dtype,
                ),
            ])),
        }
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
            ProjectionFormat::Nvfp4 => {
                ProjectionWeights::Nvfp4(self.nvfp4_weights(module_path_in_layer))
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

    fn nvfp4_weights(&self, module_path_in_layer: &str) -> Nvfp4ProjectionWeights {
        Nvfp4ProjectionWeights {
            module_name: self.module_name(module_path_in_layer),
        }
    }
}
