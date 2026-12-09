use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_nvfp4_activation_quantization::nvfp4_global_quantization_scale::nvfp4_global_quantization_scale;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_decoder_layout_and_tensor_schemas::tiny_decoder_layout_and_tensor_schemas;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TinySyntheticShard {
    pub nvfp4_input_global_scale: f32,
}

impl TinySyntheticShard {
    #[must_use]
    pub fn calibrated_to_unit_activation_absmax() -> Self {
        Self {
            nvfp4_input_global_scale: nvfp4_global_quantization_scale(1.0),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of an architecture without a decoder layout and tensor schemas, or of a shard that cannot be generated or edited.
    pub fn contents(
        self,
        architecture: &dyn ModelArchitecture,
    ) -> Result<SafetensorsShardContents, CudaBackendTestsError> {
        tiny_decoder_layout_and_tensor_schemas(architecture).and_then(
            |decoder_layout_and_tensor_schemas| {
                self.contents_of(&decoder_layout_and_tensor_schemas)
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of a shard that cannot be generated or edited.
    pub fn contents_of(
        self,
        DecoderLayoutAndTensorSchemas {
            decoder_layout,
            tensor_schemas,
        }: &DecoderLayoutAndTensorSchemas,
    ) -> Result<SafetensorsShardContents, CudaBackendTestsError> {
        let input_global_scale_bytes = F32Dtype.encode_from_f32(&[self.nvfp4_input_global_scale]);
        let routed_expert_tensor_names = match &decoder_layout.layers {
            DecoderStackLayout::FullAttention(layers) => {
                Self::routed_expert_input_global_scale_tensor_names(layers)
            }
            DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) => {
                Self::routed_expert_input_global_scale_tensor_names(layers)
            }
        };

        decoder_layout
            .projections()
            .into_iter()
            .filter_map(|ProjectionLayout { weights, .. }| match weights {
                ProjectionWeights::Nvfp4(nvfp4_weights) => {
                    Some(nvfp4_weights.tensor_names.input_global_scale.clone())
                }
                ProjectionWeights::Fp8E4m3PerOutputChannel(_)
                | ProjectionWeights::Unquantized(_) => None,
            })
            .chain(routed_expert_tensor_names)
            .try_fold(
                SyntheticSafetensorsShard { seed: 1 }
                    .generate_contents(tensor_schemas)
                    .map_err(CudaBackendTestsError::ShardNotGenerated)?,
                |contents, tensor_name| {
                    contents
                        .with_row_replaced(&tensor_name, 0, &input_global_scale_bytes)
                        .map_err(CudaBackendTestsError::ShardNotGenerated)
                },
            )
    }

    fn routed_expert_input_global_scale_tensor_names<TTokenMixer>(
        layers: &[DecoderLayerLayout<TTokenMixer>],
    ) -> Vec<String> {
        layers
            .iter()
            .flat_map(|DecoderLayerLayout { mlp, .. }| match mlp {
                MlpLayout::MixtureOfExperts(MixtureOfExpertsLayout { experts, .. }) => experts
                    .iter()
                    .flat_map(|Nvfp4SwigluExpert { gate, up, down }| {
                        [gate, up, down].map(|Nvfp4ProjectionWeights { tensor_names, .. }| {
                            tensor_names.input_global_scale.clone()
                        })
                    })
                    .collect(),
                MlpLayout::Swiglu(_) => Vec::new(),
            })
            .collect()
    }
}
