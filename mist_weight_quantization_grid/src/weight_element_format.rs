use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_nvfp4_token_quantization::e2m1_value_of_code::e2m1_value_of_code;
use mist_nvfp4_token_quantization::nearest_e2m1_code::nearest_e2m1_code;

use crate::quantized_weight::QuantizedWeight;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightElementFormat {
    E2m1,
    Fp8E4m3,
}

impl WeightElementFormat {
    #[must_use]
    pub fn nearest_element(self, value: f32) -> Option<QuantizedWeight> {
        match self {
            Self::E2m1 => {
                let code = nearest_e2m1_code(value);

                e2m1_value_of_code(code).map(|element| QuantizedWeight {
                    code,
                    dequantized_value: element,
                })
            }
            Self::Fp8E4m3 => {
                let code = F8E4m3Dtype::saturating_code_of(value);

                Some(QuantizedWeight {
                    code,
                    dequantized_value: F8E4m3Dtype::value_of_code(code),
                })
            }
        }
    }
}
