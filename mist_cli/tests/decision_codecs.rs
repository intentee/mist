use std::collections::BTreeMap;

use mist_decision_clef::clef_pending_round::ClefPendingRound;
use mist_decision_clef::clef_prompt_format::ClefPromptFormat;
use mist_decision_clef_tests::decoded_clef_question_spans::DecodedClefQuestionSpans;
use mist_decision_clef_tests::decoded_spans_of_every_question_kind::decoded_spans_of_every_question_kind;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_decision_clef_tests::tiny_clef_error::TinyClefError;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_prompt_format::KevPromptFormat;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

fn assert_decision2_score_bias(
    variant: &dyn Decision2ModelVariant,
    ProvisionedCheckpoint {
        file_paths,
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
    expected_score_bias: &Decision2ScoreBias,
) {
    let score_bias = Decision2DecisionCodec::read(
        variant,
        &file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
        &file_paths.paths_for_role(CheckpointFileRole::ScoreBias),
        tokenizer.clone(),
    )
    .map(|Decision2DecisionCodec { score_bias, .. }| score_bias);

    assert!(
        matches!(&score_bias, Ok(read_score_bias) if read_score_bias == expected_score_bias),
        "{score_bias:?}"
    );
}

fn assert_kev_head_temperature(
    variant: &dyn KevModelVariant,
    ProvisionedCheckpoint {
        file_paths,
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
    expected_temperature: f64,
) {
    let readout_temperature_bits = file_paths
        .single_path_for_role(CheckpointFileRole::DecisionHead)
        .map(|head_path| {
            KevDecisionCodec::read(variant, &head_path, tokenizer.clone()).map(
                |KevDecisionCodec {
                     pointer_head:
                         KevPointerHead {
                             readout_temperature,
                             ..
                         },
                     ..
                 }| readout_temperature.to_bits(),
            )
        });

    assert!(
        matches!(
            &readout_temperature_bits,
            Ok(Ok(bits)) if *bits == expected_temperature.to_bits()
        ),
        "{readout_temperature_bits:?}"
    );
}

#[model_trial(models = [ClefFlash], fixture = Checkpoint)]
fn clef_prompt_rendered_with_the_published_clef_flash_tokenizer_spans_every_question(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let decoded_spans = ClefPromptFormat::new(tokenizer).map(|prompt_format| {
        prompt_format
            .render_decision_rows(tokenizer, &request_with_every_question_kind())
            .map(
                |RenderedRound {
                     pending_round:
                         ClefPendingRound {
                             token_ids,
                             questions,
                         },
                     ..
                 }| {
                    questions
                        .iter()
                        .map(|question_spans| {
                            DecodedClefQuestionSpans::decode(tokenizer, &token_ids, question_spans)
                        })
                        .collect::<Result<Vec<DecodedClefQuestionSpans>, TinyClefError>>()
                },
            )
    });

    assert!(
        matches!(&decoded_spans, Ok(Ok(Ok(spans))) if *spans == decoded_spans_of_every_question_kind()),
        "{decoded_spans:?}"
    );
}

#[model_trial(models = [Decision2Eos0_8b], fixture = Checkpoint)]
fn decision2_codec_read_from_the_published_eos_checkpoint_biases_no_score_question(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_decision2_score_bias(
        &Decision2Eos0_8b::default(),
        provisioned_checkpoint,
        &Decision2ScoreBias {
            level_offsets: BTreeMap::new(),
        },
    );
}

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn decision2_codec_of_the_quantized_eos_read_from_its_published_source_biases_no_score_question(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_decision2_score_bias(
        &Decision2Eos0_8bNvfp4::default(),
        provisioned_checkpoint,
        &Decision2ScoreBias {
            level_offsets: BTreeMap::new(),
        },
    );
}

#[model_trial(models = [Decision2Kai0_6b], fixture = Checkpoint)]
fn decision2_codec_read_from_the_published_kai_checkpoint_biases_five_level_scores(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_decision2_score_bias(
        &Decision2Kai0_6b::default(),
        provisioned_checkpoint,
        &Decision2ScoreBias {
            level_offsets: BTreeMap::from([(
                5,
                vec![0.039_188, 0.203_049, 0.079_362, -0.151_62, -0.169_979],
            )]),
        },
    );
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn kev_codec_read_from_the_published_checkpoint_prompts_with_its_markers(
    ProvisionedCheckpoint {
        file_paths,
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let prompt_format = file_paths
        .single_path_for_role(CheckpointFileRole::DecisionHead)
        .map(|head_path| {
            KevDecisionCodec::read(&Kev0_8b::default(), &head_path, tokenizer.clone())
                .map(|KevDecisionCodec { prompt, .. }| prompt)
        });

    assert!(
        matches!(
            &prompt_format,
            Ok(Ok(KevPromptFormat {
                markers,
                max_option_count: 255,
                ..
            })) if *markers == KevPromptMarkers {
                state_start: 248_060,
                question_start: 248_061,
                option_start: 248_049,
                option_end: 248_050,
                decision_point: 248_062,
            }
        ),
        "{prompt_format:?}"
    );
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn published_kev_head_reads_with_its_fitted_temperature(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_kev_head_temperature(
        &Kev0_8b::default(),
        provisioned_checkpoint,
        2.351_095_812_567_217_4,
    );
}

#[model_trial(models = [Kev27bNvfp4], fixture = Checkpoint)]
fn published_kev_27b_head_reads_with_its_fitted_temperature(
    provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_kev_head_temperature(
        &Kev27bNvfp4::default(),
        provisioned_checkpoint,
        1.319_507_910_772_894,
    );
}

#[model_trial(models = [OpenJev1_1Fp4], fixture = Checkpoint)]
fn openjev_label_letters_are_their_own_vocabulary_tokens_in_the_published_tokenizer(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let letter_token_ids = ('A'..='Z')
        .chain('a'..='z')
        .map(|letter| {
            tokenizer
                .token_id(&letter.to_string())
                .map(|token_id| OpenJevLabel { letter, token_id })
        })
        .collect::<Result<Vec<OpenJevLabel>, TokenizerError>>();
    let every_label = OpenJevLabel::every_label(tokenizer);

    assert!(
        matches!(
            &every_label,
            Ok(labels) if matches!(&letter_token_ids, Ok(expected_labels) if expected_labels == labels)
        ),
        "{every_label:?} {letter_token_ids:?}"
    );
}
