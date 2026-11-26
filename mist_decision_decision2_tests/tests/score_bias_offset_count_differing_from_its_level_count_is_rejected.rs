use std::slice;

use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

#[test]
fn score_bias_offset_count_differing_from_its_level_count_is_rejected() {
    let score_bias_file = WrittenTemporaryFile::write(
        "score_bias.json",
        br#"{"fit": {}, "format": "dev2-score-bias-v1", "model_sha256": "0", "offsets": {"3": [0.5, -0.5]}}"#,
    )
    .unwrap();

    assert!(matches!(
        Decision2ScoreBias::read(
            slice::from_ref(&score_bias_file.path),
            &tiny_decision2_prompt_format()
        ),
        Err(Decision2Error::ScoreBiasOffsetCountMismatch {
            level_count: 3,
            offset_count: 2
        })
    ));
}
