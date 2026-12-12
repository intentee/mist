use mist_dtype::dtype::Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::decoder_layout_error::DecoderLayoutError;
use crate::projection_shape::ProjectionShape;
use crate::projection_weights::ProjectionWeights;
use crate::unquantized_projection_weights::UnquantizedProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectionLayout {
    pub weights: ProjectionWeights,
    pub shape: ProjectionShape,
}

impl ProjectionLayout {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::Nvfp4ProjectionInputNotWholeBlocks`] for NVFP4 weights whose input is not whole blocks.
    pub fn consumed_schema_entries(
        &self,
        unquantized_weight_dtype: &'static dyn Dtype,
    ) -> Result<Vec<TensorSchemaEntry>, DecoderLayoutError> {
        let ProjectionShape {
            input_width,
            output_width,
        } = self.shape;
        let output_width = u64::from(output_width.get());

        match &self.weights {
            ProjectionWeights::Fp8E4m3PerOutputChannel(weights) => Ok(weights
                .consumed_schema_entries(output_width, u64::from(input_width.columns().get()))
                .into()),
            ProjectionWeights::Nvfp4(weights) => self
                .shape
                .input_width
                .nvfp4_row_bytes()
                .map(|row_bytes| {
                    weights
                        .consumed_schema_entries(output_width, row_bytes)
                        .into()
                })
                .ok_or_else(|| DecoderLayoutError::Nvfp4ProjectionInputNotWholeBlocks {
                    module_name: weights.module_name.clone(),
                    columns: input_width.columns(),
                    block_element_count: Nvfp4RowBytes::block_element_count(),
                }),
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights { tensor_name }) => {
                Ok(vec![TensorSchemaEntry::new(
                    tensor_name.clone(),
                    vec![output_width, u64::from(input_width.columns().get())],
                    unquantized_weight_dtype,
                )])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

    use super::ProjectionLayout;
    use crate::decoder_layout_error::DecoderLayoutError;
    use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;
    use crate::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
    use crate::projection_input_width::ProjectionInputWidth;
    use crate::projection_shape::ProjectionShape;
    use crate::projection_weights::ProjectionWeights;

    #[test]
    fn nvfp4_projection_whose_input_columns_are_not_whole_blocks_is_rejected() {
        let layout = ProjectionLayout {
            weights: ProjectionWeights::Nvfp4(Nvfp4ProjectionWeights::of_module(
                "layer.proj".to_owned(),
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            )),
            shape: ProjectionShape {
                input_width: ProjectionInputWidth::of_columns(NonZeroU32::MIN.saturating_add(7)),
                output_width: NonZeroU32::MIN.saturating_add(15),
            },
        };

        assert!(matches!(
            layout.consumed_schema_entries(&Bf16Dtype),
            Err(DecoderLayoutError::Nvfp4ProjectionInputNotWholeBlocks { .. })
        ));
    }
}
