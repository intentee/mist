use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;
use crate::reference_weight_format::ReferenceWeightFormat;

/// Exact `f64` reference implementation of Qwen4's Layer-1 PLE n-gram injection sublayer.
pub struct ReferencePleLayer {
    hash_params: Qwen4NgramHashParameters,
    ngram_table: Vec<f64>,
    ngram_row_width: usize,
    key_proj: ReferenceMatrix,
    value_proj: ReferenceMatrix,
    norm_key: Vec<f64>,
    norm_query: Vec<f64>,
    norm_conv: Vec<f64>,
    conv1d_weight: Vec<f64>,
}

impl ReferencePleLayer {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        layer_prefix: &str,
        dims: &Qwen4ReferenceDimensions,
        precision: ReferenceWeightFormat,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let prefix = format!("{layer_prefix}.ple");
        let embed_prefix = format!("{prefix}.ple_embedding");
        let hyper_width = dims.hyper_width();
        let ple_embed_dim = dims.ple_embed_dim.get() as usize;
        let ngram_row_width = ple_embed_dim / PLE_NGRAM_HEAD_COUNT;

        let multipliers = ReferenceTensorDecoder::decode_i64_vector(
            checkpoint,
            &format!("{embed_prefix}.layer_multipliers"),
        )?;
        let offsets = ReferenceTensorDecoder::decode_i64_vector(
            checkpoint,
            &format!("{embed_prefix}.ngram_heads_offsets"),
        )?;
        let vocab_sizes = ReferenceTensorDecoder::decode_i64_vector(
            checkpoint,
            &format!("{embed_prefix}.ngram_heads_vocab_sizes"),
        )?;

        let first_shard_name = format!("{embed_prefix}.ngram_embedding.shard_0.weight");
        let first_shard = checkpoint.tensor(&first_shard_name).map_err(|source| {
            Qwen4F64ReferenceError::CheckpointTensorUnreadable {
                name: first_shard_name.clone(),
                source: Box::new(source),
            }
        })?;
        let rows_per_shard = first_shard.schema_entry.shape.first().copied().ok_or(
            Qwen4F64ReferenceError::InvalidTensor {
                name: first_shard_name,
                reason: "empty PLE shard shape",
            },
        )?;
        let total_rows = rows_per_shard.saturating_mul(u64::from(dims.ple_shard_count.get()));
        let hash_params = Qwen4NgramHashParameters::from_checkpoint_buffers(
            &multipliers,
            &offsets,
            &vocab_sizes,
            dims.eos_token_id,
            total_rows,
        )
        .map_err(Qwen4F64ReferenceError::NgramHash)?;

        let ngram_table = Self::load_ngram_table(checkpoint, &embed_prefix, dims, precision)?;
        let conv_len = hyper_width.saturating_mul(dims.ple_conv_kernel_size.get() as usize);

        Ok(Self {
            hash_params,
            ngram_table,
            ngram_row_width,
            key_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.key_proj.weight"),
                hyper_width,
                ple_embed_dim,
            )?,
            value_proj: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.value_proj.weight"),
                dims.hidden_size.get() as usize,
                ple_embed_dim,
            )?,
            norm_key: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.norm_key.weight"),
                hyper_width,
            )?,
            norm_query: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.norm_query.weight"),
                hyper_width,
            )?,
            norm_conv: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.norm_conv.weight"),
                hyper_width,
            )?,
            conv1d_weight: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.conv1d.weight"),
                conv_len,
            )?,
        })
    }

    pub fn apply(
        &self,
        token_ids: &[u32],
        hyper_states: &mut [Vec<f64>],
        dims: &Qwen4ReferenceDimensions,
    ) -> Result<(), Qwen4F64ReferenceError> {
        let streams = dims.hyper_connection_stream_count.get() as usize;
        let hidden = dims.hidden_size.get() as usize;
        let hyper_width = dims.hyper_width();
        let kernel_size = dims.ple_conv_kernel_size.get() as usize;
        let dilation = dims.ple_conv_dilation.get() as usize;
        let sqrt_hidden = f64::from(dims.hidden_size.get()).sqrt();

        let mut row_id_groups = vec![[0_u64; PLE_NGRAM_HEAD_COUNT]; token_ids.len()];
        self.hash_params
            .hash_sequence_tokens(
                [dims.eos_token_id, dims.eos_token_id],
                token_ids,
                &mut row_id_groups,
            )
            .map_err(Qwen4F64ReferenceError::NgramHash)?;

        let mut gated_values: Vec<Vec<f64>> = Vec::with_capacity(token_ids.len());
        let mut conv_inputs: Vec<Vec<f64>> = Vec::with_capacity(token_ids.len());

        for (token_idx, row_ids) in row_id_groups.iter().enumerate() {
            let mut embedding = Vec::with_capacity(dims.ple_embed_dim.get() as usize);
            for &row_id in row_ids {
                let start = usize::try_from(row_id)
                    .unwrap_or(0)
                    .saturating_mul(self.ngram_row_width);
                let end = start.saturating_add(self.ngram_row_width);
                embedding.extend_from_slice(self.ngram_table.get(start..end).unwrap_or(&[]));
            }

            let raw_key = self.key_proj.matvec(&embedding);
            let value = self.value_proj.matvec(&embedding);
            let key_normed = Qwen4ReferenceMath::grouped_zero_centered_rms_norm(
                &raw_key,
                &self.norm_key,
                streams,
                hidden,
                dims.rms_norm_epsilon,
            );
            let hyper = hyper_states.get(token_idx).map_or(&[][..], Vec::as_slice);
            let query_normed = Qwen4ReferenceMath::grouped_zero_centered_rms_norm(
                hyper,
                &self.norm_query,
                streams,
                hidden,
                dims.rms_norm_epsilon,
            );

            let mut gated = Vec::with_capacity(hyper_width);
            for stream in 0..streams {
                let start = stream.saturating_mul(hidden);
                let end = start.saturating_add(hidden);
                let dot = Qwen4ReferenceMath::dot(
                    key_normed.get(start..end).unwrap_or(&[]),
                    query_normed.get(start..end).unwrap_or(&[]),
                );
                let scaled = dot / sqrt_hidden;
                let sign = if scaled > 0.0 {
                    1.0
                } else if scaled < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = Qwen4ReferenceMath::sigmoid(sign * scaled.abs().max(1e-6).sqrt());
                for &v in &value {
                    gated.push(gate * v);
                }
            }

            let conv_in = Qwen4ReferenceMath::grouped_zero_centered_rms_norm(
                &gated,
                &self.norm_conv,
                streams,
                hidden,
                dims.rms_norm_epsilon,
            );
            gated_values.push(gated);
            conv_inputs.push(conv_in);
        }

        self.apply_dilated_conv_residual(
            &gated_values,
            &conv_inputs,
            hyper_states,
            hyper_width,
            kernel_size,
            dilation,
        );

        Ok(())
    }

    fn apply_dilated_conv_residual(
        &self,
        gated_values: &[Vec<f64>],
        conv_inputs: &[Vec<f64>],
        hyper_states: &mut [Vec<f64>],
        hyper_width: usize,
        kernel_size: usize,
        dilation: usize,
    ) {
        for (token_idx, hyper) in hyper_states.iter_mut().enumerate() {
            let gated = gated_values.get(token_idx).map_or(&[][..], Vec::as_slice);

            for channel in 0..hyper_width {
                let weight_base = channel.saturating_mul(kernel_size);
                let mut conv_sum = 0.0_f64;

                for tap in 0..kernel_size {
                    let lag = kernel_size
                        .saturating_sub(1)
                        .saturating_sub(tap)
                        .saturating_mul(dilation);
                    if let Some(src_pos) = token_idx.checked_sub(lag) {
                        let x = conv_inputs
                            .get(src_pos)
                            .and_then(|row| row.get(channel))
                            .copied()
                            .unwrap_or(0.0);
                        let w = self
                            .conv1d_weight
                            .get(weight_base.saturating_add(tap))
                            .copied()
                            .unwrap_or(0.0);
                        conv_sum = x.mul_add(w, conv_sum);
                    }
                }

                let ple_out =
                    gated.get(channel).copied().unwrap_or(0.0) + Qwen4ReferenceMath::silu(conv_sum);
                if let Some(slot) = hyper.get_mut(channel) {
                    *slot += ple_out;
                }
            }
        }
    }

    fn load_ngram_table(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        embed_prefix: &str,
        &Qwen4ReferenceDimensions {
            ple_shard_count, ..
        }: &Qwen4ReferenceDimensions,
        precision: ReferenceWeightFormat,
    ) -> Result<Vec<f64>, Qwen4F64ReferenceError> {
        let mut table = Vec::new();
        let fp8_scale = match precision {
            ReferenceWeightFormat::Bf16 => None,
            ReferenceWeightFormat::Nvfp4RoutedExperts => {
                Some(ReferenceTensorDecoder::decode_f32_scalar(
                    checkpoint,
                    &format!("{embed_prefix}.ngram_embedding.weight_scale"),
                )?)
            }
        };

        for shard_idx in 0..ple_shard_count.get() {
            let shard_name = format!("{embed_prefix}.ngram_embedding.shard_{shard_idx}.weight");
            let raw = ReferenceTensorDecoder::read_bytes(checkpoint, &shard_name)?;

            if let Some(scale) = fp8_scale {
                for byte in raw {
                    table.push(f64::from(F8E4m3Dtype::value_of_code(byte)) * scale);
                }
            } else {
                let (chunks, remainder) = raw.as_chunks::<2>();
                if !remainder.is_empty() {
                    return Err(Qwen4F64ReferenceError::InvalidTensor {
                        name: shard_name,
                        reason: "BF16 PLE shard byte length is odd",
                    });
                }
                for &bytes in chunks {
                    table.push(f64::from(Bf16Dtype::value_of_bits(u16::from_le_bytes(
                        bytes,
                    ))));
                }
            }
        }

        Ok(table)
    }
}
