use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::decision_codec::DecisionCodec;
use crate::rendered_round::RenderedRound;

pub trait DecisionRenderingWithMemoizedTokenization: DecisionCodec {
    fn new_memoizing_tokenizer(&self) -> MemoizingTokenizer<'_>;

    /// # Errors
    ///
    /// Returns the codec's error when the request cannot be rendered into decision rows.
    fn render_decision_rows_with_memoized_tokenization(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error>;
}
