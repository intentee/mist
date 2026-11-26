use std::collections::BTreeMap;
use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_lora_adapter::lora_target::LoraTarget;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_layer_kind::Qwen3_5LayerKind;
use mist_model_architecture_qwen3_5::qwen3_5_layer_stack::Qwen3_5LayerStack;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::kev_error::KevError;

#[derive(Clone, Copy, Debug)]
pub struct KevLoraLayout {
    pub rank: NonZeroU16,
    pub alpha: f64,
    pub dtype: &'static dyn Dtype,
}

impl KevLoraLayout {
    /// # Errors
    ///
    /// Returns [`KevError::LoraTargetsNotDerivable`] when the architecture's tensor schema does not state a two-dimensional shape for every adapted projection.
    pub fn lora_adapter_layout(
        &self,
        architecture: &Qwen3_5Architecture,
    ) -> Result<LoraAdapterLayout, KevError> {
        architecture
            .checked_consumed_tensor_schema()
            .map(|TensorSchema { entries }| {
                entries
                    .into_iter()
                    .map(|TensorSchemaEntry { name, shape, .. }| (name, shape))
                    .collect::<BTreeMap<String, Vec<u64>>>()
            })
            .and_then(|shapes| {
                let shapes = &shapes;

                architecture
                    .layer_layout
                    .layer_kinds()
                    .enumerate()
                    .flat_map(|(layer_index, layer_kind)| {
                        Self::adapted_tensors(layer_kind)
                            .into_iter()
                            .map(move |tensor| {
                                Self::lora_target(
                                    &architecture.checkpoint_layout,
                                    shapes,
                                    layer_index,
                                    tensor,
                                )
                            })
                    })
                    .collect::<Option<Vec<LoraTarget>>>()
            })
            .map(|targets| LoraAdapterLayout {
                rank: self.rank,
                alpha: self.alpha,
                dtype: self.dtype,
                targets,
            })
            .ok_or(KevError::LoraTargetsNotDerivable)
    }

    fn adapted_tensors(layer_kind: Qwen3_5LayerKind) -> Vec<Qwen3_5LayerTensor> {
        let token_mixer_tensors = match layer_kind {
            Qwen3_5LayerKind::FullAttention => vec![
                Qwen3_5LayerTensor::SelfAttnQProj,
                Qwen3_5LayerTensor::SelfAttnKProj,
                Qwen3_5LayerTensor::SelfAttnVProj,
                Qwen3_5LayerTensor::SelfAttnOProj,
            ],
            Qwen3_5LayerKind::LinearAttention => vec![
                Qwen3_5LayerTensor::LinearAttnInProjQkv,
                Qwen3_5LayerTensor::LinearAttnInProjZ,
                Qwen3_5LayerTensor::LinearAttnInProjA,
                Qwen3_5LayerTensor::LinearAttnInProjB,
                Qwen3_5LayerTensor::LinearAttnOutProj,
            ],
        };

        token_mixer_tensors
            .into_iter()
            .chain([
                Qwen3_5LayerTensor::MlpGateProj,
                Qwen3_5LayerTensor::MlpUpProj,
                Qwen3_5LayerTensor::MlpDownProj,
            ])
            .collect()
    }

    fn lora_target(
        checkpoint_layout: &Qwen3_5CheckpointLayout,
        shapes: &BTreeMap<String, Vec<u64>>,
        layer_index: usize,
        tensor: Qwen3_5LayerTensor,
    ) -> Option<LoraTarget> {
        let base_tensor_name = Qwen3_5TensorName::Layer {
            stack: Qwen3_5LayerStack::LanguageModel,
            layer_index,
            tensor,
        }
        .checkpoint_name(checkpoint_layout);

        shapes
            .get(&base_tensor_name)
            .and_then(|shape| <[u64; 2]>::try_from(shape.as_slice()).ok())
            .and_then(|[output_features, input_features]| {
                Self::width(input_features).and_then(|input_features| {
                    Self::width(output_features).map(|output_features| LoraTarget {
                        adapter_module_name: format!(
                            "base_model.model.layers.{layer_index}.{}",
                            tensor.module_path_in_layer()
                        ),
                        base_tensor_name,
                        input_features,
                        output_features,
                    })
                })
            })
    }

    fn width(dimension: u64) -> Option<NonZeroUsize> {
        usize::try_from(dimension).ok().and_then(NonZeroUsize::new)
    }
}
