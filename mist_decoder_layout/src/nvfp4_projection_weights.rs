use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::map_tensor_names::MapTensorNames;
use crate::nvfp4_projection_tensor_names::Nvfp4ProjectionTensorNames;
use crate::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Nvfp4ProjectionWeights {
    pub module_name: String,
    pub tensor_names: Nvfp4ProjectionTensorNames,
    pub weight_global_scale_form: Nvfp4WeightGlobalScaleForm,
}

impl Nvfp4ProjectionWeights {
    #[must_use]
    pub fn of_module(
        module_name: String,
        weight_global_scale_form: Nvfp4WeightGlobalScaleForm,
    ) -> Self {
        Self {
            tensor_names: Nvfp4ProjectionTensorNames::of_module(&module_name),
            module_name,
            weight_global_scale_form,
        }
    }

    #[must_use]
    pub fn consumed_schema_entries(
        &self,
        output_width: u64,
        Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
            ..
        }: Nvfp4RowBytes,
    ) -> [TensorSchemaEntry; 4] {
        let Nvfp4ProjectionTensorNames {
            packed,
            block_scale,
            weight_global_scale,
            input_global_scale,
        } = &self.tensor_names;

        [
            TensorSchemaEntry::new(
                packed.clone(),
                vec![output_width, u64::from(packed_byte_count.get())],
                &U8Dtype,
            ),
            TensorSchemaEntry::new(
                block_scale.clone(),
                vec![output_width, u64::from(block_scale_byte_count.get())],
                &F8E4m3Dtype,
            ),
            TensorSchemaEntry::new(
                weight_global_scale.clone(),
                self.weight_global_scale_form.shape(),
                self.weight_global_scale_form.dtype(),
            ),
            TensorSchemaEntry::new(input_global_scale.clone(), vec![1], &F32Dtype),
        ]
    }
}

impl MapTensorNames for Nvfp4ProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .module_name
                    .with_mapped_tensor_names(map)
                    .map(|module_name| Self {
                        module_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .tensor_names
                    .with_mapped_tensor_names(map)
                    .map(|tensor_names| Self {
                        tensor_names,
                        ..value
                    })
            })
    }
}
