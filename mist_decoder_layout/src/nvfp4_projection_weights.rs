use std::num::NonZeroU32;

use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::constants::NVFP4_BLOCK_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_GLOBAL_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_PACKED_PARAMETER_NAME;
use crate::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Nvfp4ProjectionWeights {
    pub module_name: String,
    pub weight_global_scale_form: Nvfp4WeightGlobalScaleForm,
}

impl Nvfp4ProjectionWeights {
    #[must_use]
    pub fn block_scale_tensor_name(&self) -> String {
        self.parameter_tensor_name(NVFP4_BLOCK_SCALE_PARAMETER_NAME)
    }

    #[must_use]
    pub fn checked_weight_schema_entries(
        &self,
        output_width: u64,
        input_width: u64,
    ) -> Option<[TensorSchemaEntry; 3]> {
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
                            self.packed_tensor_name(),
                            vec![output_width, u64::from(packed_byte_count.get())],
                            &U8Dtype,
                        ),
                        TensorSchemaEntry::new(
                            self.block_scale_tensor_name(),
                            vec![output_width, u64::from(block_scale_byte_count.get())],
                            &F8E4m3Dtype,
                        ),
                        TensorSchemaEntry::new(
                            self.global_scale_tensor_name(),
                            self.weight_global_scale_form.shape(),
                            self.weight_global_scale_form.dtype(),
                        ),
                    ]
                },
            )
    }

    #[must_use]
    pub fn global_scale_tensor_name(&self) -> String {
        self.parameter_tensor_name(NVFP4_GLOBAL_SCALE_PARAMETER_NAME)
    }

    #[must_use]
    pub fn input_global_scale_schema_entry(&self) -> TensorSchemaEntry {
        TensorSchemaEntry::new(self.input_global_scale_tensor_name(), vec![1], &F32Dtype)
    }

    #[must_use]
    pub fn input_global_scale_tensor_name(&self) -> String {
        self.parameter_tensor_name(NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME)
    }

    #[must_use]
    pub fn packed_tensor_name(&self) -> String {
        self.parameter_tensor_name(NVFP4_PACKED_PARAMETER_NAME)
    }

    fn parameter_tensor_name(&self, parameter_name: &str) -> String {
        format!("{}.{parameter_name}", self.module_name)
    }
}
