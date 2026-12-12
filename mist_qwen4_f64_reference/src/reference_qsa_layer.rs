use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::projected_qsa_inputs::ProjectedQsaInputs;
use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;
use crate::split_query_and_gate::SplitQueryAndGate;

/// Exact `f64` reference implementation of a Qwen4 QSA (`full_attention` with 4-token micro-block indexer) layer.
pub struct ReferenceQsaLayer {
    q_proj: ReferenceMatrix,
    k_proj: ReferenceMatrix,
    v_proj: ReferenceMatrix,
    o_proj: ReferenceMatrix,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    indexer_qk_proj: ReferenceMatrix,
    indexer_q_norm: Vec<f64>,
    indexer_k_norm: Vec<f64>,
}

impl ReferenceQsaLayer {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        layer_prefix: &str,
        &Qwen4ReferenceDimensions {
            hidden_size,
            qsa_query_head_count,
            qsa_kv_head_count,
            qsa_head_dim,
            qsa_indexer_head_count,
            qsa_indexer_head_dim,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let prefix = format!("{layer_prefix}.self_attn");
        let hidden = hidden_size.get() as usize;
        let q_heads = qsa_query_head_count.get() as usize;
        let kv_heads = qsa_kv_head_count.get() as usize;
        let head_dim = qsa_head_dim.get() as usize;
        let q_width = q_heads.saturating_mul(head_dim);
        let kv_width = kv_heads.saturating_mul(head_dim);
        let idx_heads = qsa_indexer_head_count.get() as usize;
        let idx_dim = qsa_indexer_head_dim.get() as usize;
        let idx_qk_width = idx_heads.saturating_add(1).saturating_mul(idx_dim);

        Ok(Self {
            q_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.q_proj.weight"),
                q_width.saturating_mul(2),
                hidden,
            )?,
            k_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.k_proj.weight"),
                kv_width,
                hidden,
            )?,
            v_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.v_proj.weight"),
                kv_width,
                hidden,
            )?,
            o_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.o_proj.weight"),
                hidden,
                q_width,
            )?,
            q_norm: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.q_norm.weight"),
                head_dim,
            )?,
            k_norm: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.k_norm.weight"),
                head_dim,
            )?,
            indexer_qk_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.indexer.index_qk_proj.weight"),
                idx_qk_width,
                hidden,
            )?,
            indexer_q_norm: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.indexer.q_layernorm.weight"),
                idx_dim,
            )?,
            indexer_k_norm: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.indexer.k_layernorm.weight"),
                idx_dim,
            )?,
        })
    }

    pub fn forward(&self, inputs: &[Vec<f64>], dims: &Qwen4ReferenceDimensions) -> Vec<Vec<f64>> {
        let q_heads = dims.qsa_query_head_count.get() as usize;
        let kv_heads = dims.qsa_kv_head_count.get() as usize;
        let head_dim = dims.qsa_head_dim.get() as usize;
        let compress_ratio = dims.qsa_indexer_compress_ratio.get() as usize;
        let heads_per_kv = q_heads.checked_div(kv_heads).unwrap_or(1).max(1);
        let attn_scale = 1.0 / f64::from(dims.qsa_head_dim.get()).sqrt();

        let ProjectedQsaInputs {
            queries: prepared_q,
            gates,
            keys: prepared_k,
            values: prepared_v,
            index_queries: idx_queries,
            raw_index_keys: raw_idx_keys,
        } = self.project_inputs(inputs, dims);
        let compressed_keys = self.build_compressed_keys(&raw_idx_keys, dims);

        let mut outputs = Vec::with_capacity(inputs.len());
        for pos in 0..inputs.len() {
            let selected_positions = Self::select_kv_positions(
                pos,
                idx_queries.get(pos).map_or(&[][..], Vec::as_slice),
                &compressed_keys,
                dims,
                compress_ratio,
            );
            let token_q = prepared_q.get(pos).map_or(&[][..], Vec::as_slice);
            let token_gate = gates.get(pos).map_or(&[][..], Vec::as_slice);
            let mut gated_concat = Vec::with_capacity(q_heads.saturating_mul(head_dim));

            for head in 0..q_heads {
                let kv_head = head.checked_div(heads_per_kv).unwrap_or(0);
                let q_vec = token_q.get(head).map_or(&[][..], Vec::as_slice);
                let scores: Vec<f64> = selected_positions
                    .iter()
                    .map(|&kv_pos| {
                        let k_vec = prepared_k
                            .get(kv_pos)
                            .and_then(|heads| heads.get(kv_head))
                            .map_or(&[][..], Vec::as_slice);
                        Qwen4ReferenceMath::dot(q_vec, k_vec) * attn_scale
                    })
                    .collect();
                let probs = Qwen4ReferenceMath::softmax(&scores);
                let mut head_acc = vec![0.0_f64; head_dim];

                for (&kv_pos, &prob) in selected_positions.iter().zip(&probs) {
                    let v_vec = prepared_v
                        .get(kv_pos)
                        .and_then(|heads| heads.get(kv_head))
                        .map_or(&[][..], Vec::as_slice);
                    for (acc, &val) in head_acc.iter_mut().zip(v_vec) {
                        *acc = prob.mul_add(val, *acc);
                    }
                }

                let gate_base = head.saturating_mul(head_dim);
                for (col, val) in head_acc.into_iter().enumerate() {
                    let gate_val = token_gate
                        .get(gate_base.saturating_add(col))
                        .copied()
                        .unwrap_or(0.0);
                    gated_concat.push(val * Qwen4ReferenceMath::sigmoid(gate_val));
                }
            }

            outputs.push(self.o_proj.matvec(&gated_concat));
        }

        outputs
    }

    fn build_compressed_keys(
        &self,
        raw_idx_keys: &[Vec<f64>],
        &Qwen4ReferenceDimensions {
            qsa_indexer_compress_ratio,
            qsa_indexer_head_dim,
            qsa_rotary_dim,
            rms_norm_epsilon,
            rope_theta,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> Vec<Vec<f64>> {
        let compress_ratio = qsa_indexer_compress_ratio.get() as usize;
        let idx_dim = qsa_indexer_head_dim.get() as usize;
        let rotary_dim = qsa_rotary_dim.get() as usize;
        let complete_groups = raw_idx_keys.len().checked_div(compress_ratio).unwrap_or(0);
        let divisor = f64::from(qsa_indexer_compress_ratio.get());

        (0..complete_groups)
            .map(|group_idx| {
                let mut mean = vec![0.0_f64; idx_dim];
                let start = group_idx.saturating_mul(compress_ratio);
                for offset in 0..compress_ratio {
                    if let Some(row) = raw_idx_keys.get(start.saturating_add(offset)) {
                        for (acc, &val) in mean.iter_mut().zip(row) {
                            *acc += val;
                        }
                    }
                }
                for acc in &mut mean {
                    *acc /= divisor;
                }
                let normed = Qwen4ReferenceMath::zero_centered_rms_norm(
                    &mean,
                    &self.indexer_k_norm,
                    rms_norm_epsilon,
                );
                let group_start_pos = u32::try_from(start).unwrap_or(u32::MAX);
                Qwen4ReferenceMath::apply_partial_rope(
                    &normed,
                    rotary_dim,
                    group_start_pos,
                    rope_theta,
                )
            })
            .collect()
    }

    fn prepare_query_and_gate(
        q_gate: &[f64],
        q_norm: &[f64],
        q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_u32: u32,
        &Qwen4ReferenceDimensions {
            rms_norm_epsilon,
            rope_theta,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> SplitQueryAndGate {
        let mut token_q = Vec::with_capacity(q_heads);
        let mut token_gate = Vec::with_capacity(q_heads.saturating_mul(head_dim));

        for head in 0..q_heads {
            let base = head.saturating_mul(head_dim.saturating_mul(2));
            let q_raw = q_gate
                .get(base..base.saturating_add(head_dim))
                .unwrap_or(&[]);
            let g_raw = q_gate
                .get(base.saturating_add(head_dim)..base.saturating_add(head_dim.saturating_mul(2)))
                .unwrap_or(&[]);
            let q_normed =
                Qwen4ReferenceMath::zero_centered_rms_norm(q_raw, q_norm, rms_norm_epsilon);
            token_q.push(Qwen4ReferenceMath::apply_partial_rope(
                &q_normed, rotary_dim, pos_u32, rope_theta,
            ));
            token_gate.extend_from_slice(g_raw);
        }

        SplitQueryAndGate {
            queries: token_q,
            gate: token_gate,
        }
    }

    fn project_inputs(
        &self,
        inputs: &[Vec<f64>],
        dims: &Qwen4ReferenceDimensions,
    ) -> ProjectedQsaInputs {
        let q_heads = dims.qsa_query_head_count.get() as usize;
        let kv_heads = dims.qsa_kv_head_count.get() as usize;
        let head_dim = dims.qsa_head_dim.get() as usize;
        let rotary_dim = dims.qsa_rotary_dim.get() as usize;
        let idx_heads = dims.qsa_indexer_head_count.get() as usize;
        let idx_dim = dims.qsa_indexer_head_dim.get() as usize;

        let mut queries = Vec::with_capacity(inputs.len());
        let mut gates = Vec::with_capacity(inputs.len());
        let mut keys = Vec::with_capacity(inputs.len());
        let mut values = Vec::with_capacity(inputs.len());
        let mut index_queries = Vec::with_capacity(inputs.len());
        let mut raw_index_keys = Vec::with_capacity(inputs.len());

        for (pos, input_row) in inputs.iter().enumerate() {
            let pos_u32 = u32::try_from(pos).unwrap_or(u32::MAX);
            let q_gate = self.q_proj.matvec(input_row);
            let raw_k = self.k_proj.matvec(input_row);
            let raw_v = self.v_proj.matvec(input_row);
            let idx_qk = self.indexer_qk_proj.matvec(input_row);

            let SplitQueryAndGate {
                queries: token_q,
                gate: token_gate,
            } = Self::prepare_query_and_gate(
                &q_gate,
                &self.q_norm,
                q_heads,
                head_dim,
                rotary_dim,
                pos_u32,
                dims,
            );

            let mut token_k = Vec::with_capacity(kv_heads);
            let mut token_v = Vec::with_capacity(kv_heads);
            for head in 0..kv_heads {
                let base = head.saturating_mul(head_dim);
                let k_raw = raw_k
                    .get(base..base.saturating_add(head_dim))
                    .unwrap_or(&[]);
                let v_raw = raw_v
                    .get(base..base.saturating_add(head_dim))
                    .unwrap_or(&[]);
                let k_normed = Qwen4ReferenceMath::zero_centered_rms_norm(
                    k_raw,
                    &self.k_norm,
                    dims.rms_norm_epsilon,
                );
                token_k.push(Qwen4ReferenceMath::apply_partial_rope(
                    &k_normed,
                    rotary_dim,
                    pos_u32,
                    dims.rope_theta,
                ));
                token_v.push(v_raw.to_vec());
            }

            let mut token_idx_q = Vec::with_capacity(idx_heads);
            for head in 0..idx_heads {
                let base = head.saturating_mul(idx_dim);
                let q_raw = idx_qk
                    .get(base..base.saturating_add(idx_dim))
                    .unwrap_or(&[]);
                let q_normed = Qwen4ReferenceMath::zero_centered_rms_norm(
                    q_raw,
                    &self.indexer_q_norm,
                    dims.rms_norm_epsilon,
                );
                token_idx_q.push(Qwen4ReferenceMath::apply_partial_rope(
                    &q_normed,
                    rotary_dim,
                    pos_u32,
                    dims.rope_theta,
                ));
            }
            let k_idx_base = idx_heads.saturating_mul(idx_dim);
            let k_idx_raw = idx_qk
                .get(k_idx_base..k_idx_base.saturating_add(idx_dim))
                .unwrap_or(&[]);

            queries.push(token_q);
            gates.push(token_gate);
            keys.push(token_k);
            values.push(token_v);
            index_queries.push(token_idx_q);
            raw_index_keys.push(k_idx_raw.to_vec());
        }

        ProjectedQsaInputs {
            queries,
            gates,
            keys,
            values,
            index_queries,
            raw_index_keys,
        }
    }

    fn select_kv_positions(
        pos: usize,
        idx_queries: &[Vec<f64>],
        compressed_keys: &[Vec<f64>],
        dims: &Qwen4ReferenceDimensions,
        compress_ratio: usize,
    ) -> Vec<usize> {
        let complete_groups = pos
            .saturating_add(1)
            .checked_div(compress_ratio)
            .unwrap_or(0);
        let group_budget = dims.qsa_top_k_groups();
        let score_divisor = f64::from(dims.qsa_indexer_head_dim.get()).sqrt();

        let selected_groups: Vec<usize> = if complete_groups <= group_budget {
            (0..complete_groups).collect()
        } else {
            let mut scored: Vec<(f64, usize)> = (0..complete_groups)
                .map(|group_idx| {
                    let key_vec = compressed_keys
                        .get(group_idx)
                        .map_or(&[][..], Vec::as_slice);
                    let score_sum: f64 = idx_queries
                        .iter()
                        .map(|q_vec| Qwen4ReferenceMath::dot(q_vec, key_vec).max(0.0))
                        .sum();
                    (score_sum / score_divisor, group_idx)
                })
                .collect();
            scored.sort_by(|&(score_a, idx_a), &(score_b, idx_b)| {
                score_b.total_cmp(&score_a).then_with(|| idx_a.cmp(&idx_b))
            });
            let mut groups: Vec<usize> = scored
                .into_iter()
                .take(group_budget)
                .map(|(_, group_idx)| group_idx)
                .collect();
            groups.sort_unstable();
            groups
        };

        let mut kv_positions = Vec::new();
        for group_idx in selected_groups {
            let start = group_idx.saturating_mul(compress_ratio);
            for offset in 0..compress_ratio {
                kv_positions.push(start.saturating_add(offset));
            }
        }
        let tail_start = complete_groups.saturating_mul(compress_ratio);
        for kv_pos in tail_start..=pos {
            kv_positions.push(kv_pos);
        }

        kv_positions
    }
}
