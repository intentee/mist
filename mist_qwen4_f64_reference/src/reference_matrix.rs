use mist_dtype_f4_e2m1::constants::E2M1_CODE_BITS;
use mist_dtype_f4_e2m1::constants::E2M1_CODE_MASK;
use mist_dtype_f4_e2m1::e2m1_value_of_code::e2m1_value_of_code;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;

const NVFP4_BLOCK_ELEMENTS: usize = 16;

/// Row-major `f64` matrix `[out_rows, in_cols]` loaded from a Qwen4 safetensors checkpoint.
#[derive(Clone, Debug)]
pub struct ReferenceMatrix {
    pub out_rows: usize,
    pub in_cols: usize,
    pub values: Vec<f64>,
}

impl ReferenceMatrix {
    pub fn load_bf16(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let values = ReferenceTensorDecoder::decode_bf16_vector(
            checkpoint,
            name,
            out_rows.saturating_mul(in_cols),
        )?;

        Ok(Self {
            out_rows,
            in_cols,
            values,
        })
    }

    pub fn load_nvfp4(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        prefix: &str,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let packed_name = format!("{prefix}.weight");
        let block_scale_name = format!("{prefix}.weight_scale");
        let global_scale_name = format!("{prefix}.weight_scale_2");

        let packed = ReferenceTensorDecoder::read_bytes(checkpoint, &packed_name)?;
        let block_scales = ReferenceTensorDecoder::read_bytes(checkpoint, &block_scale_name)?;
        let scale2 = ReferenceTensorDecoder::decode_f32_scalar(checkpoint, &global_scale_name)?;

        let packed_per_row = in_cols / 2;
        let blocks_per_row = in_cols / NVFP4_BLOCK_ELEMENTS;
        if packed.len() != out_rows.saturating_mul(packed_per_row)
            || block_scales.len() != out_rows.saturating_mul(blocks_per_row)
        {
            return Err(Qwen4F64ReferenceError::InvalidTensor {
                name: packed_name,
                reason: "NVFP4 packed/scale tensor byte length mismatch",
            });
        }

        let mut values = Vec::with_capacity(out_rows.saturating_mul(in_cols));
        for row in 0..out_rows {
            let packed_row_off = row.saturating_mul(packed_per_row);
            let scale_row_off = row.saturating_mul(blocks_per_row);

            for col in 0..in_cols {
                let byte = packed
                    .get(packed_row_off.saturating_add(col / 2))
                    .copied()
                    .unwrap_or(0);
                let nibble = if col % 2 == 0 {
                    byte & E2M1_CODE_MASK
                } else {
                    (byte >> E2M1_CODE_BITS) & E2M1_CODE_MASK
                };
                let fp4_val = f64::from(e2m1_value_of_code(nibble).unwrap_or(0.0));
                let scale_byte = block_scales
                    .get(scale_row_off.saturating_add(col / NVFP4_BLOCK_ELEMENTS))
                    .copied()
                    .unwrap_or(0);
                let block_scale = f64::from(F8E4m3Dtype::value_of_code(scale_byte));
                values.push(fp4_val * block_scale * scale2);
            }
        }

        Ok(Self {
            out_rows,
            in_cols,
            values,
        })
    }

    pub fn matvec(&self, input: &[f64]) -> Vec<f64> {
        (0..self.out_rows)
            .map(|row| {
                let start = row.saturating_mul(self.in_cols);
                let end = start.saturating_add(self.in_cols);
                let row_slice = self.values.get(start..end).unwrap_or(&[]);

                Qwen4ReferenceMath::dot(row_slice, input)
            })
            .collect()
    }
}
