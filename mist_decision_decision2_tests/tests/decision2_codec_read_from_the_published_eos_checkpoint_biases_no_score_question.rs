use std::collections::BTreeMap;

use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;

#[test]
fn decision2_codec_read_from_the_published_eos_checkpoint_biases_no_score_question() {
    let eos = Decision2Eos0_8b::default();
    let paths = |role| cached_paths_for_role(&eos.checkpoint_pin, role).unwrap();

    assert_eq!(
        Decision2DecisionCodec::read(
            &eos,
            &paths(CheckpointFileRole::DecisionHead),
            &paths(CheckpointFileRole::ScoreBias),
            paths(CheckpointFileRole::Tokenizer).first().unwrap(),
        )
        .unwrap()
        .score_bias,
        Decision2ScoreBias {
            level_offsets: BTreeMap::new(),
        }
    );
}
