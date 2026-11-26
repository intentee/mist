use std::collections::BTreeMap;

use mist_decision::decision_codec::DecisionCodec;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef::clef_pending_round::ClefPendingRound;
use mist_decision_clef_tests::decoded_clef_question_spans::DecodedClefQuestionSpans;
use mist_decision_clef_tests::decoded_spans_of_every_question_kind::decoded_spans_of_every_question_kind;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_decision_clef_tests::tiny_clef_error::TinyClefError;
use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_prompt_format::KevPromptFormat;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_tokenizer::tokenizer_error::TokenizerError;

fn assert_decision2_score_bias(
    variant: &dyn Decision2ModelVariant,
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
    expected_score_bias: &Decision2ScoreBias,
) {
    let score_bias = file_paths
        .single_path_for_role(CheckpointFileRole::Tokenizer)
        .map(|tokenizer_path| {
            Decision2DecisionCodec::read(
                variant,
                &file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
                &file_paths.paths_for_role(CheckpointFileRole::ScoreBias),
                &tokenizer_path,
            )
            .map(|Decision2DecisionCodec { score_bias, .. }| score_bias)
        });

    assert!(
        matches!(&score_bias, Ok(Ok(read_score_bias)) if read_score_bias == expected_score_bias),
        "{score_bias:?}"
    );
}

#[model_trial(models = [ClefFlash], fixture = Checkpoint)]
fn clef_codec_read_from_the_published_clef_flash_checkpoint_spans_every_question(
    ProvisionedCheckpoint {
        file_paths,
        tokenizer,
        ..
    }: &ProvisionedCheckpoint,
) {
    let decoded_spans = file_paths
        .single_path_for_role(CheckpointFileRole::Tokenizer)
        .map(|tokenizer_path| {
            ClefDecisionCodec::read(
                &ClefFlash::default(),
                &file_paths.paths_for_role(CheckpointFileRole::WeightsShard),
                &file_paths.paths_for_role(CheckpointFileRole::DecisionHead),
                &tokenizer_path,
            )
            .map(|codec| {
                codec
                    .render_decision_rows(&request_with_every_question_kind())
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
                                    DecodedClefQuestionSpans::decode(
                                        tokenizer,
                                        &token_ids,
                                        question_spans,
                                    )
                                })
                                .collect::<Result<Vec<DecodedClefQuestionSpans>, TinyClefError>>()
                        },
                    )
            })
        });

    assert!(
        matches!(&decoded_spans, Ok(Ok(Ok(Ok(spans)))) if *spans == decoded_spans_of_every_question_kind()),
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
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
) {
    let prompt_format = file_paths
        .single_path_for_role(CheckpointFileRole::DecisionHead)
        .and_then(|head_path| {
            file_paths
                .single_path_for_role(CheckpointFileRole::Tokenizer)
                .map(|tokenizer_path| {
                    KevDecisionCodec::read(&Kev0_8b::default(), &head_path, &tokenizer_path)
                        .map(|KevDecisionCodec { prompt, .. }| prompt)
                })
        });

    assert!(
        matches!(
            &prompt_format,
            Ok(Ok(prompt)) if *prompt == KevPromptFormat {
                markers: KevPromptMarkers {
                    state_start: 248_060,
                    question_start: 248_061,
                    option_start: 248_049,
                    option_end: 248_050,
                    decision_point: 248_062,
                },
                max_option_count: 255,
            }
        ),
        "{prompt_format:?}"
    );
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn published_kev_head_reads_with_its_fitted_temperature(
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
) {
    let readout_temperature_bits = file_paths
        .single_path_for_role(CheckpointFileRole::DecisionHead)
        .map(|head_path| {
            KevPointerHead::read(&head_path, &Kev0_8b::default().pointer_head_layout).map(
                |KevPointerHead {
                     readout_temperature,
                     ..
                 }| readout_temperature.to_bits(),
            )
        });

    assert!(
        matches!(
            &readout_temperature_bits,
            Ok(Ok(bits)) if *bits == 2.351_095_812_567_217_4_f64.to_bits()
        ),
        "{readout_temperature_bits:?}"
    );
}

#[model_trial(models = [Kev0_8b], fixture = Checkpoint)]
fn published_openjev_letters_are_single_tokens(
    ProvisionedCheckpoint { tokenizer, .. }: &ProvisionedCheckpoint,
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
