use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_expert_weights::ReferenceExpertWeights;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;
use crate::reference_weight_format::ReferenceWeightFormat;

/// Exact `f64` reference implementation of Qwen4's routed + sigmoid-gated shared `MoE` sublayer.
pub struct ReferenceMoeLayer {
    router_gate: ReferenceMatrix,
    routed_experts: Vec<ReferenceExpertWeights>,
    shared_expert: ReferenceExpertWeights,
    shared_expert_gate: ReferenceMatrix,
}

impl ReferenceMoeLayer {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        layer_prefix: &str,
        &Qwen4ReferenceDimensions {
            hidden_size,
            routed_expert_count,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            ..
        }: &Qwen4ReferenceDimensions,
        precision: ReferenceWeightFormat,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let prefix = format!("{layer_prefix}.mlp");
        let hidden = hidden_size.get() as usize;
        let expert_count = routed_expert_count.get() as usize;
        let moe_inter = moe_intermediate_size.get() as usize;
        let shared_inter = shared_expert_intermediate_size.get() as usize;

        let router_gate = ReferenceMatrix::load_bf16(
            checkpoint,
            &format!("{prefix}.gate.weight"),
            expert_count,
            hidden,
        )?;
        let shared_expert_gate = ReferenceMatrix::load_bf16(
            checkpoint,
            &format!("{prefix}.shared_expert_gate.weight"),
            1,
            hidden,
        )?;
        let shared_expert = ReferenceExpertWeights {
            gate: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.shared_expert.gate_proj.weight"),
                shared_inter,
                hidden,
            )?,
            up: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.shared_expert.up_proj.weight"),
                shared_inter,
                hidden,
            )?,
            down: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.shared_expert.down_proj.weight"),
                hidden,
                shared_inter,
            )?,
        };

        let routed_experts = match precision {
            ReferenceWeightFormat::Bf16 => {
                Self::load_bf16_experts(checkpoint, &prefix, expert_count, moe_inter, hidden)?
            }
            ReferenceWeightFormat::Nvfp4RoutedExperts => {
                Self::load_nvfp4_experts(checkpoint, &prefix, expert_count, moe_inter, hidden)?
            }
        };

        Ok(Self {
            router_gate,
            routed_experts,
            shared_expert,
            shared_expert_gate,
        })
    }

    pub fn forward(
        &self,
        inputs: &[Vec<f64>],
        &Qwen4ReferenceDimensions {
            hidden_size,
            experts_per_token,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> Vec<Vec<f64>> {
        let hidden = hidden_size.get() as usize;
        let top_k = experts_per_token.get() as usize;

        inputs
            .iter()
            .map(|input| {
                let router_logits = self.router_gate.matvec(input);
                let router_probs = Qwen4ReferenceMath::softmax(&router_logits);
                let mut ranked: Vec<(f64, usize)> = router_probs
                    .into_iter()
                    .enumerate()
                    .map(|(idx, prob)| (prob, idx))
                    .collect();
                ranked.sort_by(|&(prob_a, idx_a), &(prob_b, idx_b)| {
                    prob_b.total_cmp(&prob_a).then_with(|| idx_a.cmp(&idx_b))
                });
                let top_entries: Vec<(f64, usize)> = ranked.into_iter().take(top_k).collect();
                let top_sum: f64 = top_entries.iter().map(|&(prob, _)| prob).sum();

                let mut output = vec![0.0_f64; hidden];
                for &(prob, expert_idx) in &top_entries {
                    let weight = prob / top_sum;
                    if let Some(expert) = self.routed_experts.get(expert_idx) {
                        for (acc, val) in output.iter_mut().zip(expert.forward(input)) {
                            *acc = weight.mul_add(val, *acc);
                        }
                    }
                }

                let shared_gate_logit = self
                    .shared_expert_gate
                    .matvec(input)
                    .first()
                    .copied()
                    .unwrap_or(0.0);
                let shared_gate = Qwen4ReferenceMath::sigmoid(shared_gate_logit);
                for (acc, val) in output.iter_mut().zip(self.shared_expert.forward(input)) {
                    *acc = shared_gate.mul_add(val, *acc);
                }

                output
            })
            .collect()
    }

    fn load_bf16_experts(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        prefix: &str,
        expert_count: usize,
        moe_inter: usize,
        hidden: usize,
    ) -> Result<Vec<ReferenceExpertWeights>, Qwen4F64ReferenceError> {
        let gate_up_per_expert = moe_inter.saturating_mul(2).saturating_mul(hidden);
        let gate_elements = moe_inter.saturating_mul(hidden);
        let down_per_expert = hidden.saturating_mul(moe_inter);
        let gate_up_all = ReferenceTensorDecoder::decode_bf16_vector(
            checkpoint,
            &format!("{prefix}.experts.gate_up_proj"),
            expert_count.saturating_mul(gate_up_per_expert),
        )?;
        let down_all = ReferenceTensorDecoder::decode_bf16_vector(
            checkpoint,
            &format!("{prefix}.experts.down_proj"),
            expert_count.saturating_mul(down_per_expert),
        )?;

        Ok((0..expert_count)
            .map(|expert_idx| {
                let gu_base = expert_idx.saturating_mul(gate_up_per_expert);
                let down_base = expert_idx.saturating_mul(down_per_expert);
                ReferenceExpertWeights {
                    gate: ReferenceMatrix {
                        out_rows: moe_inter,
                        in_cols: hidden,
                        values: gate_up_all
                            .get(gu_base..gu_base.saturating_add(gate_elements))
                            .unwrap_or(&[])
                            .to_vec(),
                    },
                    up: ReferenceMatrix {
                        out_rows: moe_inter,
                        in_cols: hidden,
                        values: gate_up_all
                            .get(
                                gu_base.saturating_add(gate_elements)
                                    ..gu_base.saturating_add(gate_up_per_expert),
                            )
                            .unwrap_or(&[])
                            .to_vec(),
                    },
                    down: ReferenceMatrix {
                        out_rows: hidden,
                        in_cols: moe_inter,
                        values: down_all
                            .get(down_base..down_base.saturating_add(down_per_expert))
                            .unwrap_or(&[])
                            .to_vec(),
                    },
                }
            })
            .collect())
    }

    fn load_nvfp4_experts(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        prefix: &str,
        expert_count: usize,
        moe_inter: usize,
        hidden: usize,
    ) -> Result<Vec<ReferenceExpertWeights>, Qwen4F64ReferenceError> {
        let mut routed_experts = Vec::with_capacity(expert_count);
        for expert_idx in 0..expert_count {
            let expert_prefix = format!("{prefix}.experts.{expert_idx}");
            routed_experts.push(ReferenceExpertWeights {
                gate: ReferenceMatrix::load_nvfp4(
                    checkpoint,
                    &format!("{expert_prefix}.gate_proj"),
                    moe_inter,
                    hidden,
                )?,
                up: ReferenceMatrix::load_nvfp4(
                    checkpoint,
                    &format!("{expert_prefix}.up_proj"),
                    moe_inter,
                    hidden,
                )?,
                down: ReferenceMatrix::load_nvfp4(
                    checkpoint,
                    &format!("{expert_prefix}.down_proj"),
                    hidden,
                    moe_inter,
                )?,
            });
        }

        Ok(routed_experts)
    }
}
