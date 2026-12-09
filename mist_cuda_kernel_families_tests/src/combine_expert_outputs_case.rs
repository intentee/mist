use std::num::NonZeroU32;

use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_routed_experts_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::expert_assignments_case::ExpertAssignmentsCase;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug)]
pub struct CombineExpertOutputsCase {
    pub assignments: ExpertAssignmentsCase,
    pub column_count: NonZeroU32,
    pub token_expert_routing_weights: Vec<f32>,
    pub expert_outputs: Vec<f32>,
}

impl CombineExpertOutputsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        assignments: ExpertAssignmentsCase,
        column_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let columns = usize::try_from(column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let assignment_count = assignments.token_experts.len();
        let mut generator = SplitMix64::new(71);
        let mut values = |count: usize| -> Vec<f32> {
            (0..count)
                .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
                .collect()
        };

        Ok(Self {
            token_expert_routing_weights: values(assignment_count)
                .into_iter()
                .map(f32::abs)
                .collect(),
            expert_outputs: values(assignment_count.saturating_mul(columns)),
            assignments,
            column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let token_expert_routing_weights = case_device_memory
            .uploaded(&F32Dtype.encode_from_f32(&self.token_expert_routing_weights))?;
        let assignment_grouped_row_indices = case_device_memory.uploaded(
            &self
                .assignments
                .reference_assignment_grouped_row_indices()
                .iter()
                .flat_map(|row| row.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let expert_output_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.expert_outputs))?;
        let output_rows = case_device_memory.allocated(
            self.output_element_count()?
                .saturating_mul(size_of::<u16>()),
        )?;

        kernels
            .routed_experts()
            .combine_expert_outputs(
                kernels.device(),
                CombineExpertOutputs {
                    token_expert_routing_weights: *token_expert_routing_weights,
                    assignment_grouped_row_indices: *assignment_grouped_row_indices,
                    expert_output_rows: *expert_output_rows,
                    experts_per_token: self.assignments.routing.experts_per_token,
                    column_count: self.column_count,
                    token_count: self.assignments.token_count,
                    output_rows: *output_rows,
                },
            )
            .map_err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that do not round trip through BF16, or of dimensions that do not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<[Vec<f64>; 2], KernelFamiliesTestsError> {
        let columns = usize::try_from(self.column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let experts_per_token = usize::try_from(self.assignments.routing.experts_per_token.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let expert_outputs = Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.expert_outputs))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)?;
        let assignment_grouped_row_indices =
            self.assignments.reference_assignment_grouped_row_indices();
        let terms_of = |token: usize, column: usize| -> Vec<f64> {
            (0..experts_per_token)
                .map(|rank| {
                    let assignment = token.saturating_mul(experts_per_token).saturating_add(rank);
                    let row = assignment_grouped_row_indices
                        .get(assignment)
                        .and_then(|&row| usize::try_from(row).ok())
                        .unwrap_or(usize::MAX);

                    f64::from(
                        self.token_expert_routing_weights
                            .get(assignment)
                            .copied()
                            .unwrap_or(f32::NAN),
                    ) * expert_outputs
                        .get(row.saturating_mul(columns).saturating_add(column))
                        .copied()
                        .unwrap_or(f64::NAN)
                })
                .collect()
        };
        let element_terms: Vec<Vec<f64>> = (0..self.output_element_count()?)
            .map(|element| {
                terms_of(
                    element.checked_div(columns).unwrap_or(usize::MAX),
                    element.checked_rem(columns).unwrap_or(usize::MAX),
                )
            })
            .collect();

        Ok([
            element_terms
                .iter()
                .map(|terms| terms.iter().sum())
                .collect(),
            element_terms
                .iter()
                .map(|terms| terms.iter().map(|term| term.abs()).sum())
                .collect(),
        ])
    }

    fn output_element_count(&self) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(
            self.assignments
                .token_count
                .get()
                .saturating_mul(self.column_count.get()),
        )
        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
    }
}
