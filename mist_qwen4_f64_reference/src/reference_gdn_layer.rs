use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;

/// Exact `f64` reference implementation of a Qwen4 Gated `DeltaNet` (`linear_attention`) layer.
pub struct ReferenceGdnLayer {
    in_proj_qkv: ReferenceMatrix,
    in_proj_z: ReferenceMatrix,
    in_proj_a: ReferenceMatrix,
    in_proj_b: ReferenceMatrix,
    conv1d_weight: Vec<f64>,
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
    norm_weight: Vec<f64>,
    out_proj: ReferenceMatrix,
}

impl ReferenceGdnLayer {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        layer_prefix: &str,
        &Qwen4ReferenceDimensions {
            hidden_size,
            linear_attention_key_head_count,
            linear_attention_key_head_dim,
            linear_attention_value_head_count,
            linear_attention_value_head_dim,
            linear_attention_conv_kernel_size,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let prefix = format!("{layer_prefix}.linear_attn");
        let hidden = hidden_size.get() as usize;
        let key_width = (linear_attention_key_head_count.get() as usize)
            .saturating_mul(linear_attention_key_head_dim.get() as usize);
        let value_heads = linear_attention_value_head_count.get() as usize;
        let value_head_dim = linear_attention_value_head_dim.get() as usize;
        let value_width = value_heads.saturating_mul(value_head_dim);
        let qkv_width = key_width.saturating_mul(2).saturating_add(value_width);
        let conv_kernel = linear_attention_conv_kernel_size.get() as usize;

        Ok(Self {
            in_proj_qkv: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.in_proj_qkv.weight"),
                qkv_width,
                hidden,
            )?,
            in_proj_z: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.in_proj_z.weight"),
                value_width,
                hidden,
            )?,
            in_proj_a: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.in_proj_a.weight"),
                value_heads,
                hidden,
            )?,
            in_proj_b: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.in_proj_b.weight"),
                value_heads,
                hidden,
            )?,
            conv1d_weight: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.conv1d.weight"),
                qkv_width.saturating_mul(conv_kernel),
            )?,
            a_log: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.A_log"),
                value_heads,
            )?,
            dt_bias: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.dt_bias"),
                value_heads,
            )?,
            norm_weight: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.norm.weight"),
                value_head_dim,
            )?,
            out_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.out_proj.weight"),
                hidden,
                value_width,
            )?,
        })
    }

    pub fn forward(
        &self,
        inputs: &[Vec<f64>],
        &Qwen4ReferenceDimensions {
            linear_attention_key_head_count,
            linear_attention_value_head_count,
            linear_attention_key_head_dim,
            linear_attention_value_head_dim,
            linear_attention_conv_kernel_size,
            rms_norm_epsilon,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> Vec<Vec<f64>> {
        let key_heads = linear_attention_key_head_count.get() as usize;
        let value_heads = linear_attention_value_head_count.get() as usize;
        let key_dim = linear_attention_key_head_dim.get() as usize;
        let value_dim = linear_attention_value_head_dim.get() as usize;
        let key_width = key_heads.saturating_mul(key_dim);
        let value_width = value_heads.saturating_mul(value_dim);
        let qkv_width = key_width.saturating_mul(2).saturating_add(value_width);
        let conv_kernel = linear_attention_conv_kernel_size.get() as usize;
        let query_scale = 1.0 / f64::from(linear_attention_key_head_dim.get()).sqrt();
        let value_heads_per_key = value_heads.checked_div(key_heads).unwrap_or(1).max(1);

        let raw_qkv: Vec<Vec<f64>> = inputs
            .iter()
            .map(|row| self.in_proj_qkv.matvec(row))
            .collect();
        let mut states = vec![vec![0.0_f64; key_dim.saturating_mul(value_dim)]; value_heads];
        let mut outputs = Vec::with_capacity(inputs.len());

        for (pos, input_row) in inputs.iter().enumerate() {
            let z_row = self.in_proj_z.matvec(input_row);
            let a_row = self.in_proj_a.matvec(input_row);
            let b_row = self.in_proj_b.matvec(input_row);
            let conv_qkv = self.causal_conv_silu(&raw_qkv, pos, qkv_width, conv_kernel);

            let mut gated_concat = Vec::with_capacity(value_width);

            for v_head in 0..value_heads {
                let k_head = v_head.checked_div(value_heads_per_key).unwrap_or(0);
                let q_start = k_head.saturating_mul(key_dim);
                let k_start = key_width.saturating_add(k_head.saturating_mul(key_dim));
                let v_start = key_width
                    .saturating_mul(2)
                    .saturating_add(v_head.saturating_mul(value_dim));
                let q_norm: Vec<f64> = Qwen4ReferenceMath::l2_normalize(
                    conv_qkv
                        .get(q_start..q_start.saturating_add(key_dim))
                        .unwrap_or(&[]),
                    rms_norm_epsilon,
                )
                .into_iter()
                .map(|val| val * query_scale)
                .collect();
                let k_norm = Qwen4ReferenceMath::l2_normalize(
                    conv_qkv
                        .get(k_start..k_start.saturating_add(key_dim))
                        .unwrap_or(&[]),
                    rms_norm_epsilon,
                );
                let v_slice = conv_qkv
                    .get(v_start..v_start.saturating_add(value_dim))
                    .unwrap_or(&[]);

                let beta = Qwen4ReferenceMath::sigmoid(b_row.get(v_head).copied().unwrap_or(0.0));
                let a_val = a_row.get(v_head).copied().unwrap_or(0.0);
                let dt_b = self.dt_bias.get(v_head).copied().unwrap_or(0.0);
                let a_rate = self.a_log.get(v_head).copied().unwrap_or(0.0).exp();
                let decay = (-a_rate * Qwen4ReferenceMath::softplus(a_val + dt_b)).exp();

                let head_out = states.get_mut(v_head).map_or_else(
                    || vec![0.0_f64; value_dim],
                    |state| {
                        Self::step_delta_rule(
                            state, &q_norm, &k_norm, v_slice, decay, beta, value_dim,
                        )
                    },
                );

                let z_start = v_head.saturating_mul(value_dim);
                let z_slice = z_row
                    .get(z_start..z_start.saturating_add(value_dim))
                    .unwrap_or(&[]);
                gated_concat.extend(Qwen4ReferenceMath::rms_norm_with_sigmoid_gate(
                    &head_out,
                    z_slice,
                    &self.norm_weight,
                    rms_norm_epsilon,
                ));
            }

            outputs.push(self.out_proj.matvec(&gated_concat));
        }

        outputs
    }

    fn causal_conv_silu(
        &self,
        raw_qkv: &[Vec<f64>],
        pos: usize,
        qkv_width: usize,
        conv_kernel: usize,
    ) -> Vec<f64> {
        let mut out = Vec::with_capacity(qkv_width);

        for channel in 0..qkv_width {
            let w_base = channel.saturating_mul(conv_kernel);
            let mut sum = 0.0_f64;
            for tap in 0..conv_kernel {
                let lag = conv_kernel.saturating_sub(1).saturating_sub(tap);
                if let Some(src_pos) = pos.checked_sub(lag) {
                    let x = raw_qkv
                        .get(src_pos)
                        .and_then(|row| row.get(channel))
                        .copied()
                        .unwrap_or(0.0);
                    let w = self
                        .conv1d_weight
                        .get(w_base.saturating_add(tap))
                        .copied()
                        .unwrap_or(0.0);
                    sum = x.mul_add(w, sum);
                }
            }
            out.push(Qwen4ReferenceMath::silu(sum));
        }

        out
    }

    fn step_delta_rule(
        state: &mut [f64],
        query: &[f64],
        key: &[f64],
        value: &[f64],
        decay: f64,
        beta: f64,
        value_dim: usize,
    ) -> Vec<f64> {
        for entry in state.iter_mut() {
            *entry *= decay;
        }

        let mut v_pred = vec![0.0_f64; value_dim];
        for (k_idx, &k_val) in key.iter().enumerate() {
            let row_base = k_idx.saturating_mul(value_dim);
            for (v_idx, pred) in v_pred.iter_mut().enumerate() {
                let entry = state
                    .get(row_base.saturating_add(v_idx))
                    .copied()
                    .unwrap_or(0.0);
                *pred = entry.mul_add(k_val, *pred);
            }
        }

        let delta: Vec<f64> = value
            .iter()
            .zip(&v_pred)
            .map(|(&target, &pred)| beta * (target - pred))
            .collect();

        for (k_idx, &k_val) in key.iter().enumerate() {
            let row_base = k_idx.saturating_mul(value_dim);
            for (v_idx, &d_val) in delta.iter().enumerate() {
                if let Some(slot) = state.get_mut(row_base.saturating_add(v_idx)) {
                    *slot = k_val.mul_add(d_val, *slot);
                }
            }
        }

        let mut head_out = vec![0.0_f64; value_dim];
        for (k_idx, &q_val) in query.iter().enumerate() {
            let row_base = k_idx.saturating_mul(value_dim);
            for (v_idx, out_val) in head_out.iter_mut().enumerate() {
                let entry = state
                    .get(row_base.saturating_add(v_idx))
                    .copied()
                    .unwrap_or(0.0);
                *out_val = entry.mul_add(q_val, *out_val);
            }
        }

        head_out
    }
}
