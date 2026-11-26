#[derive(Clone, Debug, PartialEq)]
pub struct OpenJevChunkScores {
    pub option_indices: Vec<usize>,
    pub winner_option_index: usize,
    pub scores_relative_to_winner: Vec<f64>,
}
