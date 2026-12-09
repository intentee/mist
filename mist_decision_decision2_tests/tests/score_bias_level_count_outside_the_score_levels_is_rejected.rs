use std::slice;

use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_temporary_file_fixture::written_temporary_file::WrittenTemporaryFile;

#[test]
fn score_bias_level_count_outside_the_score_levels_is_rejected() {
    let score_bias_file = WrittenTemporaryFile::write(
        "score_bias.json",
        br#"{"fit": {}, "format": "dev2-score-bias-v1", "model_sha256": "0", "offsets": {"4": [0.5, -0.5, 0.25, -0.25]}}"#,
    )
    .unwrap();

    assert!(matches!(
        Decision2ScoreBias::read(
            slice::from_ref(&score_bias_file.path),
            &tiny_decision2_prompt_format()
        ),
        Err(Decision2Error::ScoreBiasLevelCountOutOfRange {
            level_count: 4,
            min_level_count: 2,
            max_level_count: 3
        })
    ));
}
