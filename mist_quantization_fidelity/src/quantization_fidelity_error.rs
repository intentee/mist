use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantizationFidelityError {
    #[error(
        "question {question_index} of record {record_index} has no unique most probable option"
    )]
    AnswerNotUnique {
        record_index: usize,
        question_index: usize,
    },
    #[error("the paired bootstrap has no record to resample")]
    NoRecords,
    #[error(
        "question {question_index} of record {record_index} has different option counts in the reference and the quantized scores"
    )]
    OptionCountsDiffer {
        record_index: usize,
        question_index: usize,
    },
    #[error(
        "record {record_index} has different question counts in its expected answers, reference and quantized scores"
    )]
    QuestionCountsDiffer { record_index: usize },
    #[error("record {record_index} holds no question")]
    RecordWithoutQuestions { record_index: usize },
    #[error("the records exceed the 32-bit counters of the resampling stream")]
    RecordCountExceedsU32(#[source] TryFromIntError),
    #[error(
        "{resample_count} resampled differences hold no interval at the sorted indices of the 95 % percentile interval"
    )]
    IntervalIndexOutsideResamples { resample_count: usize },
    #[error("draw {draw} of resample {resample} draws no record index")]
    RecordIndexDrawFailed { resample: u32, draw: u32 },
    #[error("resampled record {record_index} lies outside the {record_count} records")]
    ResampledRecordOutsideRecords {
        record_index: usize,
        record_count: usize,
    },
}
