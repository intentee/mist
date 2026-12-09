use std::error::Error;

use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

use crate::decision_progress::DecisionProgress;
use crate::rendered_round::RenderedRound;

pub trait DecisionCodec {
    type PendingRound: Send;
    type Error: Error;

    /// # Errors
    ///
    /// Returns the codec's error when the readout vectors of the rendered rows do not advance every question of the request.
    fn advance(
        &self,
        request: &DecisionRequest,
        pending_round: &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, Self::Error>;

    /// # Errors
    ///
    /// Returns the codec's error when the request cannot be rendered into decision rows.
    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error>;
}
