use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::round_counts::RoundCounts;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_input_geometry::DeltaRuleInputGeometry;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::kernel_launch::KernelLaunch;
use crate::kernel_launch_list::KernelLaunchList;
use crate::kernel_launch_list_entry::KernelLaunchListEntry;
use crate::launch_geometry::LaunchGeometry;
use crate::listed_geometry::ListedGeometry;
use crate::listed_tensor_map::ListedTensorMap;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Debug)]
pub struct KernelLaunchListBuilder<TCountExpression: CountExpression> {
    step_capacity: TCountExpression::RoundCounts,
    delta_rule_input_geometries: Vec<DeltaRuleInputGeometry<TCountExpression>>,
    launch_geometries: Vec<LaunchGeometry<TCountExpression>>,
    launches: Vec<KernelLaunchListEntry<TCountExpression>>,
    listed_tensor_maps: Vec<ListedTensorMap>,
}

impl<TCountExpression: CountExpression> KernelLaunchListBuilder<TCountExpression> {
    #[must_use]
    pub fn new(step_capacity: TCountExpression::Counts) -> Self {
        Self {
            step_capacity: TCountExpression::RoundCounts::of_counts(step_capacity),
            delta_rule_input_geometries: Vec::new(),
            launch_geometries: Vec::new(),
            launches: Vec::new(),
            listed_tensor_maps: Vec::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> KernelLaunchList<TCountExpression> {
        let Self {
            step_capacity,
            delta_rule_input_geometries,
            launch_geometries,
            launches,
            ..
        } = self;

        KernelLaunchList {
            step_capacity: step_capacity.counts(),
            delta_rule_input_geometries,
            launch_geometries,
            launches,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the step capacity, which every round the list launches must fit.
    pub fn push(&mut self, launch: KernelLaunch<TCountExpression>) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            geometry: LaunchGeometry { fixed_shape, .. },
        } = ListedGeometry::found_or_appended(
            &mut self.launch_geometries,
            |LaunchGeometry {
                 launch_without_buffers: known,
                 ..
             }| *known == launch_without_buffers,
            || LaunchGeometry {
                launch_without_buffers,
                fixed_shape: launch_without_buffers
                    .resolve(step_capacity)
                    .fixed_launch_shape(),
            },
        );

        let resolved_launch = launch.resolve(&self.step_capacity);

        resolved_launch
            .validate(fixed_shape)
            .and_then(|()| match (launch, resolved_launch) {
                (
                    KernelLaunch::LinearRows(arguments),
                    KernelLaunch::LinearRows(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps_if_wide_enough_for_large_calls(|layout| {
                        self.found_or_encoded_tensor_map(layout)
                    })
                    .map(|tensor_maps| KernelLaunchListEntry::LinearRows {
                        arguments: Box::new(arguments),
                        tensor_maps: tensor_maps.map(Box::new),
                        geometry_index,
                    }),
                (
                    KernelLaunch::SplitOutputLinearRows(arguments),
                    KernelLaunch::SplitOutputLinearRows(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps_if_wide_enough_for_large_calls(|layout| {
                        self.found_or_encoded_tensor_map(layout)
                    })
                    .map(|tensor_maps| KernelLaunchListEntry::SplitOutputLinearRows {
                        arguments: Box::new(arguments),
                        tensor_maps: tensor_maps.map(Box::new),
                        geometry_index,
                    }),
                (
                    KernelLaunch::Nvfp4LinearRows(arguments),
                    KernelLaunch::Nvfp4LinearRows(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps(|layout| self.found_or_encoded_tensor_map(layout))
                    .map(|tensor_maps| KernelLaunchListEntry::Nvfp4LinearRows {
                        arguments: Box::new(arguments),
                        tensor_maps: tensor_maps.map(Box::new),
                        geometry_index,
                    }),
                (
                    KernelLaunch::Fp8E4m3LinearRows(arguments),
                    KernelLaunch::Fp8E4m3LinearRows(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps(|layout| self.found_or_encoded_tensor_map(layout))
                    .map(|tensor_maps| KernelLaunchListEntry::Fp8E4m3LinearRows {
                        arguments: Box::new(arguments),
                        tensor_maps: Box::new(tensor_maps),
                        geometry_index,
                    }),
                (
                    KernelLaunch::Fp8E4m3SplitOutputLinearRows(arguments),
                    KernelLaunch::Fp8E4m3SplitOutputLinearRows(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps(|layout| self.found_or_encoded_tensor_map(layout))
                    .map(
                        |tensor_maps| KernelLaunchListEntry::Fp8E4m3SplitOutputLinearRows {
                            arguments: Box::new(arguments),
                            tensor_maps: Box::new(tensor_maps),
                            geometry_index,
                        },
                    ),
                (
                    KernelLaunch::PairedFp8E4m3AndBf16Projections(arguments),
                    KernelLaunch::PairedFp8E4m3AndBf16Projections(resolved_arguments),
                ) => resolved_arguments
                    .tensor_maps(|layout| self.found_or_encoded_tensor_map(layout))
                    .map(
                        |tensor_maps| KernelLaunchListEntry::PairedFp8E4m3AndBf16Projections {
                            arguments: Box::new(arguments),
                            tensor_maps: Box::new(tensor_maps),
                            geometry_index,
                        },
                    ),
                (launch, _) => Ok(KernelLaunchListEntry::Single {
                    launch: Box::new(launch),
                    geometry_index,
                }),
            })
            .map(|entry| self.launches.push(entry))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of the convolution and gate derivation, the chunk coefficients or their launch for one new token per sequence, whichever is invalid at the step capacity.
    pub fn push_delta_rule_input_launches(
        &mut self,
        arguments: DeriveDeltaRuleInputs<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let arguments_without_buffers = arguments.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            geometry:
                DeltaRuleInputGeometry {
                    convolution_and_token_gates_shape,
                    one_new_token_per_sequence_shape,
                    ..
                },
        } = ListedGeometry::found_or_appended(
            &mut self.delta_rule_input_geometries,
            |DeltaRuleInputGeometry {
                 arguments_without_buffers: known,
                 ..
             }| *known == arguments_without_buffers,
            || {
                let at_capacity = arguments_without_buffers.resolve(step_capacity);

                DeltaRuleInputGeometry {
                    arguments_without_buffers,
                    convolution_and_token_gates_shape: at_capacity
                        .convolution_and_token_gates
                        .fixed_launch_shape(),
                    head_normalization_and_chunk_coefficients_shape: at_capacity
                        .head_normalization_and_chunk_coefficients
                        .fixed_launch_shape(),
                    one_new_token_per_sequence_shape: at_capacity.fixed_launch_shape(),
                }
            },
        );
        let at_capacity = arguments.resolve(&self.step_capacity);

        at_capacity
            .convolution_and_token_gates
            .validate(convolution_and_token_gates_shape)
            .and_then(|()| {
                at_capacity
                    .head_normalization_and_chunk_coefficients
                    .validate()
            })
            .and_then(|()| at_capacity.validate(one_new_token_per_sequence_shape))
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::DeltaRuleInputs {
                    arguments: Box::new(arguments),
                    geometry_index,
                });
            })
    }

    fn found_or_encoded_tensor_map(
        &mut self,
        layout: TensorMapLayout,
    ) -> Result<CudaTensorMap, CudaKernelsError> {
        self.listed_tensor_maps
            .iter()
            .find(|ListedTensorMap { layout: known, .. }| *known == layout)
            .map(|&ListedTensorMap { tensor_map, .. }| tensor_map)
            .map_or_else(
                || {
                    layout.encoded().inspect(|&tensor_map| {
                        self.listed_tensor_maps
                            .push(ListedTensorMap { layout, tensor_map });
                    })
                },
                Ok,
            )
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
    use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

    use super::KernelLaunchListBuilder;
    use crate::gather_embedding_rows::GatherEmbeddingRows;
    use crate::kernel_launch::KernelLaunch;

    fn builder() -> KernelLaunchListBuilder<ForwardPassCountExpression> {
        KernelLaunchListBuilder::new(ForwardPassCounts {
            tokens: NonZeroU32::new(3).unwrap(),
            sequences: NonZeroU32::MIN,
            attention_query_tiles: NonZeroU32::new(3).unwrap(),
            attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
            delta_rule_chunks: NonZeroU32::MIN,
            convolution_token_chunks: NonZeroU32::MIN,
        })
    }

    fn embedding_gather(
        device_pointer: u64,
        column_count: u32,
    ) -> KernelLaunch<ForwardPassCountExpression> {
        let region = CudaDeviceRegion {
            device_pointer,
            byte_count: 64,
        };

        KernelLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
            embedding_rows: region,
            embedding_row_count: ForwardPassCountExpression::Fixed(NonZeroU32::new(4).unwrap()),
            column_count: NonZeroU32::new(column_count).unwrap(),
            token_ids: region,
            token_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
            gathered_rows: region,
        })
    }

    #[test]
    fn launches_differing_only_in_their_buffers_share_one_geometry() {
        let mut builder = builder();

        builder.push(embedding_gather(0, 3)).unwrap();
        builder.push(embedding_gather(4_096, 3)).unwrap();

        assert_eq!(builder.launch_geometries.len(), 1);
    }

    #[test]
    fn launches_differing_in_a_width_have_their_own_geometries() {
        let mut builder = builder();

        builder.push(embedding_gather(0, 3)).unwrap();
        builder.push(embedding_gather(0, 4)).unwrap();

        assert_eq!(builder.launch_geometries.len(), 2);
    }
}
