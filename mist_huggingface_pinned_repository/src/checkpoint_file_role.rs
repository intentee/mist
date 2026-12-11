#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointFileRole {
    EvaluationRecords,
    Tokenizer,
    WeightsShard,
}
