use std::collections::BTreeMap;

use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;

#[test]
fn published_kai_score_bias_offsets_five_level_scores() {
    let kai = Decision2Kai0_6b::default();

    assert_eq!(
        Decision2ScoreBias::read(
            cached_paths_for_role(&kai.checkpoint_pin, CheckpointFileRole::ScoreBias)
                .unwrap()
                .first()
                .unwrap(),
            &kai.prompt_format
        )
        .unwrap(),
        Decision2ScoreBias {
            level_offsets: BTreeMap::from([(
                5,
                vec![0.039_188, 0.203_049, 0.079_362, -0.151_62, -0.169_979]
            )]),
        }
    );
}
