#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointFileRole {
    CalibrationRecords,
    DecisionHead,
    EvaluationRecords,
    LoraAdapterShard,
    ScoreBias,
    Tokenizer,
    WeightsShard,
}
