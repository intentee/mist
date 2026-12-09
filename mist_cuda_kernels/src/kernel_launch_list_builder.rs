use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::round_counts::RoundCounts;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_recorded_launch::DenseProjectionRecordedLaunch;
use mist_cuda_dense_projection_kernels::tensor_map_cache::TensorMapCache;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_gated_delta_rule_kernels::delta_rule_input_geometry::DeltaRuleInputGeometry;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch::KernelLaunch;
use crate::kernel_launch_list::KernelLaunchList;
use crate::kernel_launch_list_entry::KernelLaunchListEntry;
use crate::launch_geometry::LaunchGeometry;
use crate::listed_geometry::ListedGeometry;

#[derive(Clone, Debug)]
pub struct KernelLaunchListBuilder<TCountExpression: CountExpression> {
    step_capacity: TCountExpression::RoundCounts,
    activation_quantization_geometries:
        Vec<LaunchGeometry<ActivationQuantizationLaunch<TCountExpression>>>,
    delta_rule_input_geometries: Vec<DeltaRuleInputGeometry<TCountExpression>>,
    embedding_lookup_geometries: Vec<LaunchGeometry<EmbeddingLookupLaunch<TCountExpression>>>,
    normalization_geometries: Vec<LaunchGeometry<NormalizationLaunch<TCountExpression>>>,
    swiglu_geometries: Vec<LaunchGeometry<SwigluLaunch<TCountExpression>>>,
    quantization_calibration_geometries:
        Vec<LaunchGeometry<QuantizationCalibrationLaunch<TCountExpression>>>,
    paged_attention_geometries: Vec<LaunchGeometry<PagedAttentionLaunch<TCountExpression>>>,
    gated_delta_rule_geometries: Vec<LaunchGeometry<GatedDeltaRuleLaunch<TCountExpression>>>,
    routed_experts_geometries: Vec<LaunchGeometry<RoutedExpertsLaunch<TCountExpression>>>,
    dense_projection_geometries: Vec<LaunchGeometry<DenseProjectionLaunch<TCountExpression>>>,
    launches: Vec<KernelLaunchListEntry<TCountExpression>>,
    tensor_map_cache: TensorMapCache,
}

impl<TCountExpression: CountExpression> KernelLaunchListBuilder<TCountExpression> {
    #[must_use]
    pub fn new(step_capacity: TCountExpression::Counts) -> Self {
        Self {
            step_capacity: TCountExpression::RoundCounts::of_counts(step_capacity),
            activation_quantization_geometries: Vec::new(),
            delta_rule_input_geometries: Vec::new(),
            embedding_lookup_geometries: Vec::new(),
            normalization_geometries: Vec::new(),
            swiglu_geometries: Vec::new(),
            quantization_calibration_geometries: Vec::new(),
            paged_attention_geometries: Vec::new(),
            gated_delta_rule_geometries: Vec::new(),
            routed_experts_geometries: Vec::new(),
            dense_projection_geometries: Vec::new(),
            launches: Vec::new(),
            tensor_map_cache: TensorMapCache::default(),
        }
    }

    #[must_use]
    pub fn finish(self) -> KernelLaunchList<TCountExpression> {
        let Self {
            step_capacity,
            activation_quantization_geometries,
            delta_rule_input_geometries,
            embedding_lookup_geometries,
            normalization_geometries,
            swiglu_geometries,
            quantization_calibration_geometries,
            paged_attention_geometries,
            gated_delta_rule_geometries,
            routed_experts_geometries,
            dense_projection_geometries,
            launches,
            ..
        } = self;

        KernelLaunchList {
            step_capacity: step_capacity.counts(),
            activation_quantization_geometries,
            delta_rule_input_geometries,
            embedding_lookup_geometries,
            normalization_geometries,
            swiglu_geometries,
            quantization_calibration_geometries,
            paged_attention_geometries,
            gated_delta_rule_geometries,
            routed_experts_geometries,
            dense_projection_geometries,
            launches,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the step capacity, which every round the list launches must fit.
    pub fn push(&mut self, launch: KernelLaunch<TCountExpression>) -> Result<(), CudaKernelsError> {
        match launch {
            KernelLaunch::ActivationQuantization(launch) => {
                self.push_activation_quantization(launch)
            }
            KernelLaunch::EmbeddingLookup(launch) => self.push_embedding_lookup(launch),
            KernelLaunch::Normalization(launch) => self.push_normalization(launch),
            KernelLaunch::Swiglu(launch) => self.push_swiglu(launch),
            KernelLaunch::QuantizationCalibration(launch) => {
                self.push_quantization_calibration(launch)
            }
            KernelLaunch::PagedAttention(launch) => self.push_paged_attention(launch),
            KernelLaunch::GatedDeltaRule(launch) => self.push_gated_delta_rule(launch),
            KernelLaunch::RoutedExperts(launch) => self.push_routed_experts(launch),
            KernelLaunch::DenseProjection(launch) => self.push_dense_projection(*launch),
        }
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
            geometry,
        } = ListedGeometry::found_or_appended(
            &mut self.delta_rule_input_geometries,
            |DeltaRuleInputGeometry {
                 arguments_without_buffers: known,
                 ..
             }| *known == arguments_without_buffers,
            || DeltaRuleInputGeometry::at_step_capacity(arguments_without_buffers, step_capacity),
        );

        geometry
            .validate_at_step_capacity(arguments, &self.step_capacity)
            .map_err(CudaKernelsError::DeltaRuleInputsInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::DeltaRuleInputs {
                    arguments: Box::new(arguments),
                    geometry_index,
                });
            })
    }

    fn push_activation_quantization(
        &mut self,
        launch: ActivationQuantizationLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.activation_quantization_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::ActivationQuantizationLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches
                    .push(KernelLaunchListEntry::ActivationQuantization {
                        launch: Box::new(launch),
                        geometry_index,
                    });
            })
    }

    fn push_dense_projection(
        &mut self,
        launch: DenseProjectionLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            geometry: LaunchGeometry { fixed_shape, .. },
        } = ListedGeometry::found_or_appended(
            &mut self.dense_projection_geometries,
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
        let at_step_capacity = launch.resolve(&self.step_capacity);

        at_step_capacity
            .validate(fixed_shape)
            .map_err(CudaKernelsError::DenseProjectionLaunchInvalidAtStepCapacity)
            .and_then(|()| {
                DenseProjectionRecordedLaunch::recorded(
                    launch,
                    &at_step_capacity,
                    &mut self.tensor_map_cache,
                )
                .map_err(CudaKernelsError::DenseProjectionTensorMapsNotEncoded)
            })
            .map(|recorded| {
                self.launches.push(KernelLaunchListEntry::DenseProjection {
                    launch: recorded,
                    geometry_index,
                });
            })
    }

    fn push_embedding_lookup(
        &mut self,
        launch: EmbeddingLookupLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.embedding_lookup_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::EmbeddingLookupLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::EmbeddingLookup {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }

    fn push_gated_delta_rule(
        &mut self,
        launch: GatedDeltaRuleLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.gated_delta_rule_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::GatedDeltaRuleLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::GatedDeltaRule {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }

    fn push_normalization(
        &mut self,
        launch: NormalizationLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.normalization_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::NormalizationLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::Normalization {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }

    fn push_paged_attention(
        &mut self,
        launch: PagedAttentionLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.paged_attention_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::PagedAttentionLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::PagedAttention {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }

    fn push_quantization_calibration(
        &mut self,
        launch: QuantizationCalibrationLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            ..
        } = ListedGeometry::found_or_appended(
            &mut self.quantization_calibration_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate()
            .map_err(CudaKernelsError::QuantizationCalibrationLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches
                    .push(KernelLaunchListEntry::QuantizationCalibration {
                        launch: Box::new(launch),
                        geometry_index,
                    });
            })
    }

    fn push_routed_experts(
        &mut self,
        launch: RoutedExpertsLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            geometry: LaunchGeometry { fixed_shape, .. },
        } = ListedGeometry::found_or_appended(
            &mut self.routed_experts_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate(fixed_shape)
            .map_err(CudaKernelsError::RoutedExpertsLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::RoutedExperts {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }

    fn push_swiglu(
        &mut self,
        launch: SwigluLaunch<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let launch_without_buffers = launch.without_buffers();
        let step_capacity = &self.step_capacity;
        let ListedGeometry {
            index: geometry_index,
            geometry: LaunchGeometry { fixed_shape, .. },
        } = ListedGeometry::found_or_appended(
            &mut self.swiglu_geometries,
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

        launch
            .resolve(&self.step_capacity)
            .validate(fixed_shape)
            .map_err(CudaKernelsError::SwigluLaunchInvalidAtStepCapacity)
            .map(|()| {
                self.launches.push(KernelLaunchListEntry::Swiglu {
                    launch: Box::new(launch),
                    geometry_index,
                });
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
    use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
    use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
    use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;

    use super::KernelLaunchListBuilder;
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

        KernelLaunch::EmbeddingLookup(EmbeddingLookupLaunch::GatherEmbeddingRows(
            GatherEmbeddingRows {
                embedding_rows: region,
                embedding_row_count: ForwardPassCountExpression::Fixed(NonZeroU32::new(4).unwrap()),
                column_count: NonZeroU32::new(column_count).unwrap(),
                token_ids: region,
                token_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
                gathered_rows: region,
            },
        ))
    }

    #[test]
    fn launches_differing_only_in_their_buffers_share_one_geometry() {
        let mut builder = builder();

        builder.push(embedding_gather(0, 3)).unwrap();
        builder.push(embedding_gather(4_096, 3)).unwrap();

        assert_eq!(builder.embedding_lookup_geometries.len(), 1);
    }

    #[test]
    fn launches_differing_in_a_width_have_their_own_geometries() {
        let mut builder = builder();

        builder.push(embedding_gather(0, 3)).unwrap();
        builder.push(embedding_gather(0, 4)).unwrap();

        assert_eq!(builder.embedding_lookup_geometries.len(), 2);
    }
}
