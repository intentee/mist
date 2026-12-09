use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::num::NonZeroUsize;

use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_f64_affine_layer::affine_map::AffineMap;
use mist_f64_vector_math::dot_product::dot_product;
use mist_f64_vector_math::elementwise_sum::elementwise_sum;
use mist_f64_vector_math::l2_normalized::l2_normalized;
use mist_f64_vector_math::layer_norm::LayerNorm;
use mist_f64_vector_math::sigmoid::sigmoid;
use mist_f64_vector_math::softmax::softmax;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_error::ClefError;
use crate::clef_feedforward::ClefFeedforward;
use crate::clef_head_layout::ClefHeadLayout;
use crate::clef_head_tensor::ClefHeadTensor;
use crate::clef_head_tensor_values::ClefHeadTensorValues;
use crate::clef_option_lexical_vectors::ClefOptionLexicalVectors;
use crate::clef_option_vectors::ClefOptionVectors;
use crate::clef_output_embeddings::ClefOutputEmbeddings;
use crate::clef_pending_round::ClefPendingRound;
use crate::clef_question_kind::ClefQuestionKind;
use crate::clef_question_kind_embeddings::ClefQuestionKindEmbeddings;
use crate::clef_question_spans::ClefQuestionSpans;
use crate::clef_question_vectors::ClefQuestionVectors;
use crate::clef_readout_planes::ClefReadoutPlanes;
use crate::clef_request_lexical_vectors::ClefRequestLexicalVectors;
use crate::constants::RESIDUAL_FEATURE_BLOCK_COUNT;
use crate::evidence_routing_layer::EvidenceRoutingLayer;
use crate::field_decoder_layer::FieldDecoderLayer;
use crate::token_span::TokenSpan;

/// `scale.clamp(max=math.log(100.0)).exp()` of the published `joint_schema_model.py` of `Cloudflare/clef-flash` at `22b75507`.
fn capped_exponential(logit_scale: f64) -> f64 {
    logit_scale.min(100.0_f64.ln()).exp()
}

/// The norm `torch.nn.functional.cosine_similarity` divides by, floored at its default `eps` 1e-8, with which Clef's `joint_schema_model.py` calls it.
fn cosine_norm(vector: &[f64]) -> f64 {
    dot_product(vector, vector).sqrt().max(1e-8)
}

fn vector_mean(vectors: &[Vec<f64>]) -> Result<Vec<f64>, ClefError> {
    u32::try_from(vectors.len())
        .map(f64::from)
        .map_err(ClefError::SpanLengthExceedsU32)
        .and_then(|count| {
            vectors
                .split_first()
                .ok_or(ClefError::MeanOverNoVectors)
                .map(|(first, rest)| {
                    rest.iter()
                        .fold(first.clone(), |sum, vector| elementwise_sum(&sum, vector))
                        .iter()
                        .map(|sum| sum / count)
                        .collect()
                })
        })
}

pub struct ClefJointHead {
    layout: ClefHeadLayout,
    readout_width: usize,
    question_projection: AffineMap,
    option_question_projection: AffineMap,
    global_projection: AffineMap,
    option_context_projection: AffineMap,
    option_lexical_projection: AffineMap,
    question_kind_embeddings: ClefQuestionKindEmbeddings,
    evidence_routing_layers: Vec<EvidenceRoutingLayer>,
    option_summary_norm: LayerNorm,
    field_decoder_layers: Vec<FieldDecoderLayer>,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    residual_scorer: ClefFeedforward,
    prior_scale: f64,
    joint_scale: f64,
    residual_gate_weight: f64,
    routing_score_divisor: f64,
}

impl ClefJointHead {
    /// # Errors
    ///
    /// Returns the [`ClefError`] of head tensors that cannot be read, of a readout width that does not fit in memory, or of a width that does not split into its attention heads.
    pub fn read(
        head_checkpoint: &ValidatedSafetensorsCheckpoint,
        layout: ClefHeadLayout,
        readout_program: &ReadoutProgram,
    ) -> Result<Self, ClefError> {
        let readout_width = usize::try_from(readout_program.returned_width().get())
            .map_err(ClefError::ReadoutWidthExceedsUsize);

        ClefHeadTensorValues::read(head_checkpoint, layout, readout_program).and_then(
            |mut values| {
                let evidence_routing_layers = (0..layout.evidence_routing_layer_count)
                    .map(|layer_index| values.evidence_routing_layer(layer_index))
                    .collect::<Result<Vec<EvidenceRoutingLayer>, ClefError>>();
                let field_decoder_layers = (0..layout.field_decoder_layer_count)
                    .map(|layer_index| values.field_decoder_layer(layer_index))
                    .collect::<Result<Vec<FieldDecoderLayer>, ClefError>>();
                let remaining_tensors = values.take_all([
                    ClefHeadTensor::QuestionProjection,
                    ClefHeadTensor::OptionQuestionProjection,
                    ClefHeadTensor::GlobalProjection,
                    ClefHeadTensor::OptionContextProjection,
                    ClefHeadTensor::OptionLexicalProjection,
                    ClefHeadTensor::TypeEmbedding,
                    ClefHeadTensor::OptionSummaryNorm(ClefAffineParameter::Weight),
                    ClefHeadTensor::OptionSummaryNorm(ClefAffineParameter::Bias),
                    ClefHeadTensor::FieldNorm(ClefAffineParameter::Weight),
                    ClefHeadTensor::FieldNorm(ClefAffineParameter::Bias),
                    ClefHeadTensor::OptionNorm(ClefAffineParameter::Weight),
                    ClefHeadTensor::OptionNorm(ClefAffineParameter::Bias),
                    ClefHeadTensor::ResidualScorerHidden(ClefAffineParameter::Weight),
                    ClefHeadTensor::ResidualScorerHidden(ClefAffineParameter::Bias),
                    ClefHeadTensor::ResidualScorerOutput(ClefAffineParameter::Weight),
                    ClefHeadTensor::ResidualScorerOutput(ClefAffineParameter::Bias),
                    ClefHeadTensor::PriorLogitScale,
                    ClefHeadTensor::JointLogitScale,
                    ClefHeadTensor::ResidualGate,
                ]);

                readout_width.and_then(|readout_width| {
                    evidence_routing_layers.and_then(|evidence_routing_layers| {
                        field_decoder_layers.and_then(|field_decoder_layers| {
                            remaining_tensors.and_then(|remaining_tensors| {
                                Self::assembled(
                                    &values,
                                    readout_width,
                                    evidence_routing_layers,
                                    field_decoder_layers,
                                    remaining_tensors,
                                )
                            })
                        })
                    })
                })
            },
        )
    }

    fn assembled(
        values: &ClefHeadTensorValues,
        readout_width: usize,
        evidence_routing_layers: Vec<EvidenceRoutingLayer>,
        field_decoder_layers: Vec<FieldDecoderLayer>,
        [
            question_projection,
            option_question_projection,
            global_projection,
            option_context_projection,
            option_lexical_projection,
            type_embedding,
            option_summary_norm_weight,
            option_summary_norm_bias,
            field_norm_weight,
            field_norm_bias,
            option_norm_weight,
            option_norm_bias,
            residual_hidden_weight,
            residual_hidden_bias,
            residual_output_weight,
            residual_output_bias,
            prior_logit_scale,
            joint_logit_scale,
            residual_gate,
        ]: [Vec<f64>; 19],
    ) -> Result<Self, ClefError> {
        let width = values.layout.width;
        let width_size = NonZeroUsize::from(width);

        ClefHeadTensorValues::three_blocks(&type_embedding, width_size.get())
            .ok_or(ClefError::QuestionTypeEmbeddingNotThreeBlocks {
                block_length: width_size.get(),
            })
            .map(|[yes_or_no, choice, score]| Self {
                layout: values.layout,
                readout_width,
                question_projection: values.linear(question_projection),
                option_question_projection: values.linear(option_question_projection),
                global_projection: values.linear(global_projection),
                option_context_projection: values.linear(option_context_projection),
                option_lexical_projection: values.linear(option_lexical_projection),
                question_kind_embeddings: ClefQuestionKindEmbeddings {
                    yes_or_no,
                    choice,
                    score,
                },
                evidence_routing_layers,
                option_summary_norm: values.layer_norm(
                    [option_summary_norm_weight, option_summary_norm_bias],
                    width.get(),
                ),
                field_decoder_layers,
                field_norm: values.layer_norm([field_norm_weight, field_norm_bias], width.get()),
                option_norm: values.layer_norm([option_norm_weight, option_norm_bias], width.get()),
                residual_scorer: ClefFeedforward {
                    input: AffineMap {
                        weight: residual_hidden_weight,
                        bias: residual_hidden_bias,
                        input_width: width_size
                            .saturating_mul(NonZeroUsize::from(RESIDUAL_FEATURE_BLOCK_COUNT)),
                    },
                    output: AffineMap {
                        weight: residual_output_weight,
                        bias: residual_output_bias,
                        input_width: width_size,
                    },
                },
                prior_scale: capped_exponential(prior_logit_scale.iter().sum()),
                joint_scale: capped_exponential(joint_logit_scale.iter().sum()),
                residual_gate_weight: sigmoid(residual_gate.iter().sum()),
                routing_score_divisor: f64::from(width.get()).sqrt(),
            })
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of the span of an option that is empty or has a token without an output embedding row.
    pub(crate) fn option_lexical_vectors(
        &self,
        span_token_ids: &[u32],
        output_embeddings: &ClefOutputEmbeddings,
        decoded_output_embedding_rows: &mut BTreeMap<u32, Vec<f64>>,
    ) -> Result<ClefOptionLexicalVectors, ClefError> {
        span_token_ids
            .iter()
            .map(
                |&token_id| match decoded_output_embedding_rows.entry(token_id) {
                    Entry::Occupied(entry) => Ok(entry.get().clone()),
                    Entry::Vacant(entry) => output_embeddings
                        .row(token_id)
                        .map(|row| entry.insert(row).clone()),
                },
            )
            .collect::<Result<Vec<Vec<f64>>, ClefError>>()
            .and_then(|rows| vector_mean(&rows))
            .map(|lexical| ClefOptionLexicalVectors {
                projected_mean: self.option_lexical_projection.apply(&lexical),
                normalized_mean: l2_normalized(&lexical),
            })
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of hidden states or prompt tokens that do not cover the spans of the pending round, or of a token without an output embedding row.
    pub(crate) fn question_logits(
        &self,
        readout_vectors: &[Vec<f64>],
        pending_round: &ClefPendingRound,
        output_embeddings: &ClefOutputEmbeddings,
        fixed_lexical_vectors: &BTreeMap<Vec<u32>, ClefOptionLexicalVectors>,
    ) -> Result<Vec<Vec<f64>>, ClefError> {
        ClefReadoutPlanes::of_readout_vectors(readout_vectors, &self.layout, self.readout_width)
            .and_then(|readout_planes| {
                self.question_logits_of_planes(
                    &readout_planes,
                    pending_round,
                    output_embeddings,
                    fixed_lexical_vectors,
                )
            })
    }

    fn initial_field(
        &self,
        ClefQuestionVectors { question, .. }: &ClefQuestionVectors,
        kind: ClefQuestionKind,
        routed_options: &[Vec<f64>],
        projected_global: &[f64],
    ) -> Vec<f64> {
        let base_field = self.question_projection.apply(question);
        let routing_weights = softmax(
            &routed_options
                .iter()
                .map(|option| dot_product(option, &base_field) / self.routing_score_divisor)
                .collect::<Vec<f64>>(),
        );
        let option_summary = routed_options.iter().zip(routing_weights).fold(
            vec![0.0; base_field.len()],
            |summary, (option, weight)| {
                summary
                    .iter()
                    .zip(option)
                    .map(|(sum, value)| weight.mul_add(*value, *sum))
                    .collect()
            },
        );

        elementwise_sum(
            &elementwise_sum(
                &elementwise_sum(
                    &base_field,
                    &self.option_summary_norm.normalize(&option_summary),
                ),
                projected_global,
            ),
            self.question_kind_embeddings.embedding(kind),
        )
    }

    fn memoized_option_lexical_vectors<'options>(
        &self,
        span_token_ids: &[u32],
        ClefRequestLexicalVectors {
            fixed,
            of_request,
            decoded_output_embedding_rows,
        }: &'options mut ClefRequestLexicalVectors<'_>,
        output_embeddings: &ClefOutputEmbeddings,
    ) -> Result<&'options ClefOptionLexicalVectors, ClefError> {
        fixed.get(span_token_ids).map_or_else(
            || match of_request.entry(span_token_ids.to_vec()) {
                Entry::Occupied(entry) => Ok(&*entry.into_mut()),
                Entry::Vacant(entry) => self
                    .option_lexical_vectors(
                        span_token_ids,
                        output_embeddings,
                        decoded_output_embedding_rows,
                    )
                    .map(|lexical_option| &*entry.insert(lexical_option)),
            },
            Ok,
        )
    }

    fn option_logits(
        &self,
        field: &[f64],
        ClefQuestionVectors { question, options }: &ClefQuestionVectors,
        routed_options: &[Vec<f64>],
        global: &[f64],
    ) -> Vec<f64> {
        let anchor = l2_normalized(&elementwise_sum(question, global));
        let field_norm = cosine_norm(field);

        options
            .iter()
            .zip(routed_options)
            .map(
                |(
                    ClefOptionVectors {
                        normalized_lexical_mean,
                        ..
                    },
                    routed,
                )| {
                    let option = self.option_norm.normalize(routed);
                    let features: Vec<f64> = field
                        .iter()
                        .copied()
                        .chain(option.iter().copied())
                        .chain(
                            field
                                .iter()
                                .zip(&option)
                                .map(|(field, option)| field * option),
                        )
                        .chain(
                            field
                                .iter()
                                .zip(&option)
                                .map(|(field, option)| (field - option).abs()),
                        )
                        .collect();
                    let residual: f64 = self.residual_scorer.apply(&features).iter().sum();
                    let joint = self.joint_scale.mul_add(
                        dot_product(field, &option) / (field_norm * cosine_norm(&option)),
                        residual,
                    );

                    self.residual_gate_weight.mul_add(
                        joint,
                        self.prior_scale * dot_product(normalized_lexical_mean, &anchor),
                    )
                },
            )
            .collect()
    }

    fn question_logits_of_planes(
        &self,
        ClefReadoutPlanes {
            normalized_hidden_states,
            evidence_routing_layer_keys_and_values,
            field_decoder_layer_keys_and_values,
        }: &ClefReadoutPlanes,
        ClefPendingRound {
            token_ids,
            questions,
        }: &ClefPendingRound,
        output_embeddings: &ClefOutputEmbeddings,
        fixed_lexical_vectors: &BTreeMap<Vec<u32>, ClefOptionLexicalVectors>,
    ) -> Result<Vec<Vec<f64>>, ClefError> {
        let global = normalized_hidden_states
            .last()
            .ok_or(ClefError::HiddenStatesMissing)?;
        let mut request_lexical_vectors = ClefRequestLexicalVectors {
            fixed: fixed_lexical_vectors,
            of_request: BTreeMap::new(),
            decoded_output_embedding_rows: BTreeMap::new(),
        };
        let question_vectors = questions
            .iter()
            .map(|question_spans| {
                self.question_vectors(
                    normalized_hidden_states,
                    token_ids,
                    question_spans,
                    output_embeddings,
                    &mut request_lexical_vectors,
                )
            })
            .collect::<Result<Vec<ClefQuestionVectors>, ClefError>>()?;
        let routed_options = self
            .evidence_routing_layers
            .iter()
            .zip(evidence_routing_layer_keys_and_values)
            .fold(
                question_vectors
                    .iter()
                    .flat_map(|ClefQuestionVectors { options, .. }| {
                        options
                            .iter()
                            .map(|ClefOptionVectors { query, .. }| query.clone())
                    })
                    .collect::<Vec<Vec<f64>>>(),
                |options, (layer, keys_and_values)| layer.route(&options, keys_and_values),
            );
        let mut routed_option_iterator = routed_options.into_iter();
        let routed_options_per_question: Vec<Vec<Vec<f64>>> = question_vectors
            .iter()
            .map(|ClefQuestionVectors { options, .. }| {
                routed_option_iterator
                    .by_ref()
                    .take(options.len())
                    .collect()
            })
            .collect();
        let projected_global = self.global_projection.apply(global);
        let fields: Vec<Vec<f64>> = question_vectors
            .iter()
            .zip(questions)
            .zip(&routed_options_per_question)
            .map(|((vectors, ClefQuestionSpans { kind, .. }), routed)| {
                self.initial_field(vectors, *kind, routed, &projected_global)
            })
            .collect();

        Ok(self
            .field_decoder_layers
            .iter()
            .zip(field_decoder_layer_keys_and_values)
            .fold(fields, |fields, (layer, keys_and_values)| {
                layer.decode(&fields, keys_and_values)
            })
            .iter()
            .map(|field| self.field_norm.normalize(field))
            .zip(question_vectors.iter().zip(&routed_options_per_question))
            .map(|(field, (vectors, routed))| self.option_logits(&field, vectors, routed, global))
            .collect())
    }

    fn question_vectors(
        &self,
        normalized_hidden_states: &[Vec<f64>],
        token_ids: &[u32],
        ClefQuestionSpans {
            question_span,
            option_spans,
            ..
        }: &ClefQuestionSpans,
        output_embeddings: &ClefOutputEmbeddings,
        request_lexical_vectors: &mut ClefRequestLexicalVectors<'_>,
    ) -> Result<ClefQuestionVectors, ClefError> {
        Self::span_mean(normalized_hidden_states, *question_span).and_then(|question| {
            let option_question = self.option_question_projection.apply(&question);

            option_spans
                .iter()
                .map(|&option_span| {
                    Self::span_mean(normalized_hidden_states, option_span).and_then(|context| {
                        token_ids
                            .get(option_span.start..option_span.end)
                            .ok_or(ClefError::SpanOutsideTokenIds {
                                start: option_span.start,
                                end: option_span.end,
                                token_count: token_ids.len(),
                            })
                            .and_then(|span_token_ids| {
                                self.memoized_option_lexical_vectors(
                                    span_token_ids,
                                    request_lexical_vectors,
                                    output_embeddings,
                                )
                            })
                            .map(
                                |ClefOptionLexicalVectors {
                                     projected_mean,
                                     normalized_mean,
                                 }| {
                                    ClefOptionVectors {
                                        query: elementwise_sum(
                                            &elementwise_sum(
                                                &self.option_context_projection.apply(&context),
                                                projected_mean,
                                            ),
                                            &option_question,
                                        ),
                                        normalized_lexical_mean: normalized_mean.clone(),
                                    }
                                },
                            )
                    })
                })
                .collect::<Result<Vec<ClefOptionVectors>, ClefError>>()
                .map(|options| ClefQuestionVectors { question, options })
        })
    }

    fn span_mean(
        normalized_hidden_states: &[Vec<f64>],
        TokenSpan { start, end }: TokenSpan,
    ) -> Result<Vec<f64>, ClefError> {
        normalized_hidden_states
            .get(start..end)
            .ok_or(ClefError::SpanOutsideHiddenStates {
                start,
                end,
                hidden_state_count: normalized_hidden_states.len(),
            })
            .and_then(vector_mean)
    }
}
