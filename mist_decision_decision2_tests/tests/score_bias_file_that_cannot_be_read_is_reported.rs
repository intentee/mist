use std::slice;

use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

#[test]
fn score_bias_file_that_cannot_be_read_is_reported() {
    let directory = WrittenTemporaryFile::write("score_bias.json", b"")
        .unwrap()
        .directory;
    let absent_path = directory.path().join("absent.json");

    assert!(matches!(
        Decision2ScoreBias::read(slice::from_ref(&absent_path), &tiny_decision2_prompt_format()),
        Err(Decision2Error::ScoreBiasFileUnreadable { path, .. }) if path == absent_path
    ));
}
