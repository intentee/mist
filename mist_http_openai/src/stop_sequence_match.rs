#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StopSequenceMatch {
    Continue { emitted_text: String },
    Stopped { prefix_before_stop: String },
}
