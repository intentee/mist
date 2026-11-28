use std::num::NonZeroU32;

use mist_cuda_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;
use mist_vector_operations::sigmoid::sigmoid;

use crate::constants::UNREAD_LOGIT_COLUMN_VALUE;
use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::expert_assignments_case::ExpertAssignmentsCase;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug)]
pub struct CombineExpertOutputsCase {
    pub assignments: ExpertAssignmentsCase,
    pub column_count: NonZeroU32,
    pub token_expert_routing_weights: Vec<f32>,
    pub expert_outputs: Vec<f32>,
    pub shared_expert_output_rows: Vec<f32>,
    pub shared_expert_gate_logits: Vec<f32>,
}

impl CombineExpertOutputsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        assignments: ExpertAssignmentsCase,
        column_count: NonZeroU32,
    ) -> Result<Self, CudaKernelsTestsError> {
        let columns = usize::try_from(column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let tokens = usize::try_from(assignments.token_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let assignment_count = assignments.token_experts.len();
        let mut generator = SplitMix64::new(71);
        let mut values = |count: usize| -> Vec<f32> {
            (0..count)
                .map(|_| generator.next_uniform_f32_between_minus_one_and_one())
                .collect()
        };

        Ok(Self {
            token_expert_routing_weights: values(assignment_count)
                .into_iter()
                .map(f32::abs)
                .collect(),
            expert_outputs: values(assignment_count.saturating_mul(columns)),
            shared_expert_output_rows: values(tokens.saturating_mul(columns)),
            shared_expert_gate_logits: values(tokens),
            assignments,
            column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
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
        let shared_expert_output_rows = case_device_memory
            .uploaded(&Bf16Dtype.encode_from_f32(&self.shared_expert_output_rows))?;
        let shared_expert_gate_logit_rows: Vec<f32> = self
            .shared_expert_gate_logits
            .iter()
            .flat_map(|&logit| [UNREAD_LOGIT_COLUMN_VALUE, logit])
            .collect();
        let shared_expert_gate_logits = case_device_memory
            .uploaded(&F32Dtype.encode_from_f32(&shared_expert_gate_logit_rows))?;
        let output_rows = case_device_memory.allocated(
            self.shared_expert_output_rows
                .len()
                .saturating_mul(size_of::<u16>()),
        )?;

        kernels
            .combine_expert_outputs(CombineExpertOutputs {
                token_expert_routing_weights: *token_expert_routing_weights,
                assignment_grouped_row_indices: *assignment_grouped_row_indices,
                expert_output_rows: *expert_output_rows,
                shared_expert_output_rows: *shared_expert_output_rows,
                shared_expert_gate_logits: TokenRowColumns {
                    rows: *shared_expert_gate_logits,
                    row_column_count: NonZeroU32::MIN.saturating_add(1),
                    first_column: 1,
                },
                experts_per_token: self.assignments.routing.experts_per_token,
                column_count: self.column_count,
                token_count: self.assignments.token_count,
                output_rows: *output_rows,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of operands that do not round trip through BF16, or of dimensions that do not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        let columns = usize::try_from(self.column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let experts_per_token = usize::try_from(self.assignments.routing.experts_per_token.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let expert_outputs = Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.expert_outputs))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)?;
        let shared_expert_output_rows = Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.shared_expert_output_rows))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)?;
        let assignment_grouped_row_indices =
            self.assignments.reference_assignment_grouped_row_indices();
        let terms_of = |token: usize, column: usize| -> Vec<f64> {
            let shared_term = |shared_weight: f64| {
                shared_weight
                    * shared_expert_output_rows
                        .get(token.saturating_mul(columns).saturating_add(column))
                        .copied()
                        .unwrap_or(f64::NAN)
            };
            let shared_weight = sigmoid(f64::from(
                self.shared_expert_gate_logits
                    .get(token)
                    .copied()
                    .unwrap_or(f32::NAN),
            ));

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
                .chain([shared_term(shared_weight)])
                .collect()
        };
        let element_terms: Vec<Vec<f64>> = (0..self.shared_expert_output_rows.len())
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
}
