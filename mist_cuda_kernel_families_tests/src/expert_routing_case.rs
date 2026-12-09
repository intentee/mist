use std::num::NonZeroU32;

use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::route_tokens::RouteTokens;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_f64_transformer::reference_token_routing::ReferenceTokenRouting;
use mist_f64_vector_math::sigmoid::sigmoid;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::routed_token::RoutedToken;

#[derive(Clone, Debug)]
pub struct ExpertRoutingCase {
    pub token_count: NonZeroU32,
    pub routing: ExpertRouting,
    pub router_logits: Vec<f32>,
    pub shared_expert_gate_logits: Vec<f32>,
}

impl ExpertRoutingCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        token_count: NonZeroU32,
        routing: ExpertRouting,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let logit_count =
            usize::try_from(token_count.get().saturating_mul(routing.expert_count.get()))
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let token_logit_count = usize::try_from(token_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let mut generator = SplitMix64::new(41);
        let mut logits = |count: usize| -> Vec<f32> {
            (0..count)
                .map(|_| {
                    (generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive() * 8.0)
                        .round()
                        / 8.0
                })
                .collect()
        };

        Ok(Self {
            token_count,
            routing,
            router_logits: logits(logit_count),
            shared_expert_gate_logits: logits(token_logit_count),
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_routed_tokens(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<RoutedToken>, KernelFamiliesTestsError> {
        let assignments_per_token = self.routing.with_shared_expert().experts_per_token;
        let assignment_count = usize::try_from(
            self.token_count
                .get()
                .saturating_mul(assignments_per_token.get()),
        )
        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let expert_count = usize::try_from(self.routing.expert_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let router_logit_rows: Vec<f32> = self
            .router_logits
            .chunks_exact(expert_count)
            .zip(&self.shared_expert_gate_logits)
            .flat_map(|(token_logits, &shared_expert_gate_logit)| {
                token_logits
                    .iter()
                    .copied()
                    .chain([shared_expert_gate_logit])
            })
            .collect();
        let router_logits =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&router_logit_rows))?;
        let logit_columns = |first_column: u32| TokenRowColumns {
            rows: *router_logits,
            row_column_count: self.routing.with_shared_expert().expert_count,
            first_column,
        };
        let token_experts =
            case_device_memory.allocated(assignment_count.saturating_mul(size_of::<u32>()))?;
        let token_expert_routing_weights =
            case_device_memory.allocated(assignment_count.saturating_mul(size_of::<f32>()))?;

        kernels
            .routed_experts()
            .route_tokens(
                kernels.device(),
                RouteTokens {
                    router_logits: logit_columns(0),
                    shared_expert_gate_logits: logit_columns(self.routing.expert_count.get()),
                    routing: self.routing,
                    token_count: self.token_count,
                    token_experts: *token_experts,
                    token_expert_routing_weights: *token_expert_routing_weights,
                },
            )
            .map_err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun)?;

        let experts = case_device_memory.downloaded_u32s(&token_experts)?;
        let weights = case_device_memory.downloaded(&token_expert_routing_weights, &F32Dtype)?;
        let assignments_per_token = usize::try_from(assignments_per_token.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        experts
            .chunks(assignments_per_token)
            .zip(weights.chunks(assignments_per_token))
            .map(|(experts, weights)| {
                experts
                    .iter()
                    .map(|&expert| usize::try_from(expert))
                    .collect::<Result<Vec<usize>, _>>()
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
                    .map(|experts| RoutedToken {
                        experts,
                        weights: weights.to_vec(),
                    })
            })
            .collect()
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn reference_routed_tokens(&self) -> Result<Vec<RoutedToken>, KernelFamiliesTestsError> {
        let expert_count = usize::try_from(self.routing.expert_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let experts_per_token = usize::try_from(self.routing.experts_per_token.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        Ok(self
            .router_logits
            .chunks(expert_count)
            .zip(&self.shared_expert_gate_logits)
            .map(|(token_logits, &shared_expert_gate_logit)| {
                let ReferenceTokenRouting {
                    experts,
                    routing_weights,
                } = ReferenceTokenRouting::of_router_logits(
                    &token_logits
                        .iter()
                        .map(|&logit| f64::from(logit))
                        .collect::<Vec<f64>>(),
                    experts_per_token,
                );

                RoutedToken {
                    experts: experts.into_iter().chain([expert_count]).collect(),
                    weights: routing_weights
                        .into_iter()
                        .chain([sigmoid(f64::from(shared_expert_gate_logit))])
                        .collect(),
                }
            })
            .collect())
    }
}
