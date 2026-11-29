use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_nvfp4_token_quantization::largest_e2m1_magnitude::largest_e2m1_magnitude;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TinySyntheticShard {
    pub nvfp4_input_global_scale: f32,
}

impl TinySyntheticShard {
    #[must_use]
    pub fn calibrated_to_unit_activation_absmax() -> Self {
        Self {
            nvfp4_input_global_scale: F8E4m3Dtype::max_finite_magnitude()
                * largest_e2m1_magnitude(),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of an architecture without a decoder layout, or of a shard that cannot be generated or edited.
    pub fn contents(
        self,
        architecture: &dyn ModelArchitecture,
    ) -> Result<SafetensorsShardContents, CudaBackendTestsError> {
        let input_global_scale_bytes = F32Dtype.encode_from_f32(&[self.nvfp4_input_global_scale]);

        architecture
            .checked_decoder_layout()
            .ok_or(CudaBackendTestsError::DecoderLayoutNotDerivable)?
            .projections()
            .into_iter()
            .filter_map(|ProjectionLayout { weights, .. }| match weights {
                ProjectionWeights::Nvfp4(nvfp4_weights) => {
                    Some(nvfp4_weights.input_global_scale_tensor_name())
                }
                ProjectionWeights::Fp8E4m3PerOutputChannel(_)
                | ProjectionWeights::Unquantized(_) => None,
            })
            .try_fold(
                SyntheticSafetensorsShard { seed: 1 }
                    .generate_contents(architecture)
                    .map_err(CudaBackendTestsError::ShardNotGenerated)?,
                |contents, tensor_name| {
                    contents
                        .with_row_replaced(&tensor_name, 0, &input_global_scale_bytes)
                        .map_err(CudaBackendTestsError::ShardNotGenerated)
                },
            )
    }
}
