use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::constants::FP8_E4M3_WEIGHT_PARAMETER_NAME;
use crate::constants::FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fp8E4m3ProjectionWeights {
    pub module_name: String,
}

impl Fp8E4m3ProjectionWeights {
    #[must_use]
    pub fn consumed_schema_entries(
        &self,
        output_width: u64,
        input_width: u64,
    ) -> [TensorSchemaEntry; 2] {
        [
            TensorSchemaEntry::new(
                self.weight_tensor_name(),
                vec![output_width, input_width],
                &F8E4m3Dtype,
            ),
            TensorSchemaEntry::new(
                self.weight_scale_tensor_name(),
                vec![output_width, 1],
                &Bf16Dtype,
            ),
        ]
    }

    #[must_use]
    pub fn weight_scale_tensor_name(&self) -> String {
        self.parameter_tensor_name(FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME)
    }

    #[must_use]
    pub fn weight_tensor_name(&self) -> String {
        self.parameter_tensor_name(FP8_E4M3_WEIGHT_PARAMETER_NAME)
    }

    fn parameter_tensor_name(&self, parameter_name: &str) -> String {
        format!("{}.{parameter_name}", self.module_name)
    }
}
