use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_kv_page_pool::CudaKvPagePool;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::layout_canonicalization::LayoutCanonicalization;
use mist_decoder_layout::map_tensor_names::MapTensorNames;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_lora_adapter::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

const SINGLE_LAYER_ACTIVATION_ROWS: NonZeroU32 = NonZeroU32::new(4).unwrap();

fn with_eight_layers(architecture: &Qwen3_5Architecture) -> Qwen3_5Architecture {
    Qwen3_5Architecture {
        layer_layout: Qwen3_5LayerLayout {
            layer_count: 8,
            ..architecture.layer_layout
        },
        ..*architecture
    }
}

fn single_layer_memory_layout_of(
    single_layer_decoder_layout: &DecoderLayout,
    &CudaMemoryLayout {
        end_device_pointer: whole_model_end_device_pointer,
        kv_page_pool:
            CudaKvPagePool {
                bytes_per_kv_page: whole_model_bytes_per_kv_page,
                ..
            },
        ..
    }: &CudaMemoryLayout,
) -> CudaMemoryLayout {
    CudaMemoryLayout::of_weights_and_workspace(
        single_layer_decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
            activation_store: CudaDeviceRegion {
                device_pointer: whole_model_end_device_pointer,
                byte_count: usize::try_from(
                    SINGLE_LAYER_ACTIVATION_ROWS
                        .get()
                        .saturating_mul(single_layer_decoder_layout.embedding.width.get())
                        .saturating_mul(u32::try_from(size_of::<u16>()).unwrap()),
                )
                .unwrap(),
            },
            whole_model_bytes_per_kv_page,
        }),
        0,
    )
    .unwrap()
    .place_kv_page_pool(tiny_cache_capacity())
    .unwrap()
}

fn decoder_layouts_of_every_layer_kind() -> Vec<DecoderLayout> {
    let lora_adapter_layout =
        LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);
    vec![
        tiny_qwen3_architecture()
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        with_eight_layers(&Qwen3_5Architecture {
            lm_head: Qwen3_5LmHead::Untied,
            ..tiny_qwen3_5_architecture()
        })
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout,
        with_eight_layers(&Qwen3_5Architecture {
            lm_head: Qwen3_5LmHead::NotInModel,
            ..tiny_fp8_qwen3_5_architecture()
        })
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout,
        with_eight_layers(&tiny_qwen3_5_moe_architecture())
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        with_eight_layers(&tiny_qwen3_5_architecture())
            .checked_adapted_decoder_layout_and_tensor_schemas(&|layer_index, tensor| {
                if tensor == Qwen3_5LayerTensor::SelfAttnQProj {
                    ProjectionAdaptation::LowRank(Box::new(
                        lora_adapter_layout.low_rank_adaptation_of_module(&format!(
                            "layers.{layer_index}.self_attn.q_proj"
                        )),
                    ))
                } else {
                    ProjectionAdaptation::Unadapted
                }
            })
            .unwrap()
            .decoder_layout,
    ]
}

fn assert_layers_of_one_canonical_layout_share_their_renamed_memory_layout(
    decoder_layout: &DecoderLayout,
) {
    let whole_model_memory_layout = CudaMemoryLayout::new(
        decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let single_layers: Vec<SingleLayer> = (0..)
        .map_while(|layer_index| {
            decoder_layout.single_layer(layer_index, SINGLE_LAYER_ACTIVATION_ROWS)
        })
        .map(|single_layer_decoder_layout| SingleLayer {
            canonicalization: LayoutCanonicalization::of_layout(&single_layer_decoder_layout),
            memory_layout: single_layer_memory_layout_of(
                &single_layer_decoder_layout,
                &whole_model_memory_layout,
            ),
        })
        .collect();
    let mut compared_pair_count: usize = 0;
    let mut remaining = single_layers.as_slice();

    while let Some((later_layer, earlier_layers)) = remaining.split_last() {
        let tensor_name_of_each_canonical_name = later_layer
            .canonicalization
            .tensor_name_of_each_canonical_name();

        for earlier_layer in earlier_layers.iter().filter(
            |SingleLayer {
                 canonicalization: earlier_layer_canonicalization,
                 ..
             }| {
                earlier_layer_canonicalization.canonically_named_layout
                    == later_layer.canonicalization.canonically_named_layout
            },
        ) {
            let renamed = earlier_layer
                .memory_layout
                .clone()
                .with_mapped_tensor_names(&|tensor_name: String| {
                    earlier_layer
                        .canonicalization
                        .canonical_name_of_each_tensor
                        .get(&tensor_name)
                        .and_then(|canonical_name| {
                            tensor_name_of_each_canonical_name.get(canonical_name.as_str())
                        })
                        .map(|&corresponding_tensor_name| corresponding_tensor_name.to_owned())
                        .ok_or(tensor_name)
                })
                .unwrap();

            assert_eq!(renamed, later_layer.memory_layout);
            compared_pair_count = compared_pair_count.saturating_add(1);
        }

        remaining = earlier_layers;
    }

    assert_ne!(compared_pair_count, 0);
}

struct SingleLayer {
    canonicalization: LayoutCanonicalization,
    memory_layout: CudaMemoryLayout,
}

#[test]
fn single_layer_memory_layout_renamed_to_another_layer_of_its_canonical_layout_is_that_layers_memory_layout()
 {
    for decoder_layout in &decoder_layouts_of_every_layer_kind() {
        assert_layers_of_one_canonical_layout_share_their_renamed_memory_layout(decoder_layout);
    }
}
