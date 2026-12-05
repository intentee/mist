use std::num::NonZeroU32;

use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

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
    pub fn checked_weight_schema_entries(
        &self,
        output_width: u64,
        input_width: u64,
    ) -> Option<[TensorSchemaEntry; 3]> {
        let Nvfp4ProjectionTensorNames {
            packed,
            block_scale,
            weight_global_scale,
            ..
        } = &self.tensor_names;

        u32::try_from(input_width)
            .ok()
            .and_then(NonZeroU32::new)
            .and_then(Nvfp4RowBytes::of_input_columns)
            .map(
                |Nvfp4RowBytes {
                     packed_byte_count,
                     block_scale_byte_count,
                 }| {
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
                    ]
                },
            )
    }

    #[must_use]
    pub fn input_global_scale_schema_entry(&self) -> TensorSchemaEntry {
        TensorSchemaEntry::new(
            self.tensor_names.input_global_scale.clone(),
            vec![1],
            &F32Dtype,
        )
    }
}
