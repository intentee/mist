use std::iter;

use mist_decoder_layout::convolution_kernel_layout::ConvolutionKernelLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_vector_operations::sigmoid::sigmoid;

use crate::convolution_history::ConvolutionHistory;
use crate::delta_rule_decay_factor::delta_rule_decay_factor;
use crate::dense_matrix::DenseMatrix;
use crate::depthwise_causal_convolution::DepthwiseCausalConvolution;
use crate::gated_delta_rule_head_state::GatedDeltaRuleHeadState;
use crate::gated_rms_norm::GatedRmsNorm;
use crate::l2_normalize::l2_normalize;
use crate::reference_dimension::reference_dimension;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::silu::silu;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaNet {
    pub in_proj_qkv: DenseMatrix,
    pub in_proj_z: DenseMatrix,
    pub in_proj_b: DenseMatrix,
    pub in_proj_a: DenseMatrix,
    pub conv1d: DepthwiseCausalConvolution,
    pub dt_bias: Vec<f64>,
    pub a_log: Vec<f64>,
    pub norm: GatedRmsNorm,
    pub out_proj: DenseMatrix,
    pub convolution_kernel_size: usize,
    pub query_key_head_dimension: usize,
    pub query_or_key_width: usize,
    pub value_head_dimension: usize,
    pub value_head_count: usize,
    pub value_heads_per_query_key_head: usize,
    pub query_scale: f64,
    pub l2_norm_epsilon: f64,
}

impl GatedDeltaNet {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing, or of a dimension that does not fit `usize`.
    pub fn read(
        GatedDeltaNetLayout {
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
            convolution_kernel:
                ConvolutionKernelLayout {
                    tensor_name: convolution_kernel_tensor_name,
                    kernel_size,
                },
            a_log_tensor_name,
            dt_bias_tensor_name,
            output_norm,
            output_projection,
            heads,
            l2_norm_epsilon,
        }: &GatedDeltaNetLayout,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        let convolution_kernel_size = reference_dimension(*kernel_size)?;

        Ok(Self {
            in_proj_qkv: tensor_values.take_projection(query_key_value_projection)?,
            in_proj_z: tensor_values.take_projection(output_gate_projection)?,
            in_proj_b: tensor_values.take_projection(beta_projection)?,
            in_proj_a: tensor_values.take_projection(decay_projection)?,
            conv1d: DepthwiseCausalConvolution::from_channel_kernels(
                &tensor_values.take(convolution_kernel_tensor_name.clone())?,
                convolution_kernel_size,
            ),
            dt_bias: tensor_values.take(dt_bias_tensor_name.clone())?,
            a_log: tensor_values.take(a_log_tensor_name.clone())?,
            norm: GatedRmsNorm {
                norm: tensor_values.take_rms_norm(output_norm)?,
            },
            out_proj: tensor_values.take_projection(output_projection)?,
            convolution_kernel_size,
            query_key_head_dimension: reference_dimension(heads.query_key_head_dimension)?,
            query_or_key_width: reference_dimension(
                heads
                    .query_key_head_count
                    .checked_mul(heads.query_key_head_dimension)
                    .ok_or(ReferenceTransformerError::QueryKeyWidthOverflow)?,
            )?,
            value_head_dimension: reference_dimension(heads.value_head_dimension)?,
            value_head_count: reference_dimension(heads.value_head_count)?,
            value_heads_per_query_key_head: usize::try_from(heads.value_heads_per_query_key_head())
                .map_err(ReferenceTransformerError::DimensionExceedsUsize)?,
            query_scale: heads.query_scale(),
            l2_norm_epsilon: *l2_norm_epsilon,
        })
    }

    #[must_use]
    pub fn mix_sequence(&self, hidden_states: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut history =
            ConvolutionHistory::zeroed(self.convolution_kernel_size, self.in_proj_qkv.row_count());
        let mut heads: Vec<GatedDeltaRuleHeadState> = iter::repeat_with(|| {
            GatedDeltaRuleHeadState::zeroed(
                self.query_key_head_dimension,
                self.value_head_dimension,
            )
        })
        .take(self.value_head_count)
        .collect();

        hidden_states
            .iter()
            .map(|hidden| self.step(hidden, &mut history, &mut heads))
            .collect()
    }

    fn step(
        &self,
        hidden: &[f64],
        history: &mut ConvolutionHistory,
        heads: &mut [GatedDeltaRuleHeadState],
    ) -> Vec<f64> {
        let mixed: Vec<f64> = self
            .conv1d
            .convolve_next_input(history, &self.in_proj_qkv.multiply_vector(hidden))
            .into_iter()
            .map(silu)
            .collect();
        let (queries, rest) = mixed.split_at(self.query_or_key_width);
        let (keys, values) = rest.split_at(self.query_or_key_width);
        let repeat = |vectors: &[f64], scale: f64| -> Vec<Vec<f64>> {
            vectors
                .chunks_exact(self.query_key_head_dimension)
                .flat_map(|vector| {
                    let normalized: Vec<f64> = l2_normalize(vector, self.l2_norm_epsilon)
                        .into_iter()
                        .map(|value| value * scale)
                        .collect();

                    iter::repeat_n(normalized, self.value_heads_per_query_key_head)
                })
                .collect()
        };
        let gates = self.in_proj_z.multiply_vector(hidden);
        let outputs: Vec<f64> = heads
            .iter_mut()
            .zip(repeat(queries, self.query_scale))
            .zip(repeat(keys, 1.0))
            .zip(values.chunks_exact(self.value_head_dimension))
            .zip(gates.chunks_exact(self.value_head_dimension))
            .zip(self.in_proj_b.multiply_vector(hidden))
            .zip(self.in_proj_a.multiply_vector(hidden))
            .zip(self.dt_bias.iter().zip(&self.a_log))
            .flat_map(
                |(
                    ((((((head, query), key), value), gate), beta_input), decay_input),
                    (dt_bias, a_log),
                )| {
                    let decay_factor = delta_rule_decay_factor(*a_log, *dt_bias, decay_input);
                    let output = head.step(&query, &key, value, decay_factor, sigmoid(beta_input));

                    self.norm.normalize(&output, gate)
                },
            )
            .collect();

        self.out_proj.multiply_vector(&outputs)
    }
}
