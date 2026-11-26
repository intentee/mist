#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointFileRole {
    DecisionHead,
    LoraAdapterShard,
    ScoreBias,
    Tokenizer,
    WeightsShard,
}
