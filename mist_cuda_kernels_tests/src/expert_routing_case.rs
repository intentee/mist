use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels::route_tokens::RouteTokens;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;
use mist_vector_operations::softmax::softmax;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::routed_logit::RoutedLogit;
use crate::routed_token::RoutedToken;

#[derive(Clone, Debug)]
pub struct ExpertRoutingCase {
    pub token_count: NonZeroU32,
    pub routing: ExpertRouting,
    pub router_logits: Vec<f32>,
}

impl ExpertRoutingCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        token_count: NonZeroU32,
        routing: ExpertRouting,
    ) -> Result<Self, CudaKernelsTestsError> {
        let logit_count =
            usize::try_from(token_count.get().saturating_mul(routing.expert_count.get()))
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let mut generator = SplitMix64::new(41);

        Ok(Self {
            token_count,
            routing,
            router_logits: (0..logit_count)
                .map(|_| {
                    (generator.next_uniform_f32_between_minus_one_and_one() * 8.0).round() / 8.0
                })
                .collect(),
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_routed_tokens(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<RoutedToken>, CudaKernelsTestsError> {
        let assignment_count = usize::try_from(
            self.token_count
                .get()
                .saturating_mul(self.routing.experts_per_token.get()),
        )
        .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let router_logits =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.router_logits))?;
        let token_experts =
            case_device_memory.allocated(assignment_count.saturating_mul(size_of::<u32>()))?;
        let token_expert_weights =
            case_device_memory.allocated(assignment_count.saturating_mul(size_of::<f32>()))?;

        kernels
            .route_tokens(RouteTokens {
                router_logits: *router_logits,
                routing: self.routing,
                token_count: self.token_count,
                token_experts: *token_experts,
                token_expert_weights: *token_expert_weights,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        let experts = case_device_memory.downloaded_u32s(&token_experts)?;
        let weights = case_device_memory.downloaded(&token_expert_weights, &F32Dtype)?;
        let experts_per_token = usize::try_from(self.routing.experts_per_token.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;

        Ok(experts
            .chunks(experts_per_token)
            .zip(weights.chunks(experts_per_token))
            .map(|(experts, weights)| RoutedToken {
                experts: experts.to_vec(),
                weights: weights.to_vec(),
            })
            .collect())
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of dimensions that do not fit `usize`.
    pub fn reference_routed_tokens(&self) -> Result<Vec<RoutedToken>, CudaKernelsTestsError> {
        let expert_count = usize::try_from(self.routing.expert_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let experts_per_token = usize::try_from(self.routing.experts_per_token.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;

        Ok(self
            .router_logits
            .chunks(expert_count)
            .map(|token_logits| {
                let mut ranked: Vec<RoutedLogit> = token_logits
                    .iter()
                    .zip(0_u32..)
                    .map(|(&logit, expert)| RoutedLogit { expert, logit })
                    .collect();

                ranked.sort_by(
                    |RoutedLogit {
                         expert: left_expert,
                         logit: left_logit,
                     },
                     RoutedLogit {
                         expert: right_expert,
                         logit: right_logit,
                     }| {
                        right_logit
                            .total_cmp(left_logit)
                            .then(left_expert.cmp(right_expert))
                    },
                );
                ranked.truncate(experts_per_token);
                ranked.sort_by_key(|&RoutedLogit { expert, .. }| expert);

                RoutedToken {
                    experts: ranked
                        .iter()
                        .map(|&RoutedLogit { expert, .. }| expert)
                        .collect(),
                    weights: softmax(
                        &ranked
                            .iter()
                            .map(|&RoutedLogit { logit, .. }| f64::from(logit))
                            .collect::<Vec<f64>>(),
                    ),
                }
            })
            .collect())
    }
}
