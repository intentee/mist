use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::fp8_e4m3_projection_tensor_names::Fp8E4m3ProjectionTensorNames;
use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct Fp8E4m3ProjectionWeights {
    pub module_name: String,
    pub tensor_names: Fp8E4m3ProjectionTensorNames,
}

impl Fp8E4m3ProjectionWeights {
    #[must_use]
    pub fn of_module(module_name: String) -> Self {
        Self {
            tensor_names: Fp8E4m3ProjectionTensorNames::of_module(&module_name),
            module_name,
        }
    }

    #[must_use]
    pub fn consumed_schema_entries(
        &self,
        output_width: u64,
        input_width: u64,
    ) -> [TensorSchemaEntry; 2] {
        let Fp8E4m3ProjectionTensorNames {
            weight,
            weight_scale,
        } = &self.tensor_names;

        [
            TensorSchemaEntry::new(
                weight.clone(),
                vec![output_width, input_width],
                &F8E4m3Dtype,
            ),
            TensorSchemaEntry::new(weight_scale.clone(), vec![output_width, 1], &Bf16Dtype),
        ]
    }
}

impl MapTensorNames for Fp8E4m3ProjectionWeights {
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
