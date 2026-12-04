use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum KevSuiteRecordsError {
    #[error("question {question_name} is labelled {label}, which is none of its options")]
    ChoiceLabelNotAnOption {
        question_name: String,
        label: String,
    },
    #[error("the records file {} cannot be read", path.display())]
    RecordsFileNotRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("line {line_number} is not a Kev-suite record")]
    RecordNotParsed {
        line_number: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error(
        "question {question_name} is labelled level {level_index}, past its {level_count} levels"
    )]
    ScoreLabelPastTheLevels {
        question_name: String,
        level_index: usize,
        level_count: usize,
    },
}
