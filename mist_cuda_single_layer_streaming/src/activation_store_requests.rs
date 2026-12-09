use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivationStoreRequests {
    pub store_row_requests: Vec<DecisionRowsRequest>,
    pub prompt_token_id_of_each_store_row: Vec<u32>,
}

impl ActivationStoreRequests {
    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::ActivationRowsExceedU32`] when the rendered requests hold more tokens than 32-bit row indices address.
    pub fn of_rendered_requests(
        rendered: &[DecisionRowsRequest],
    ) -> Result<Self, CudaSingleLayerStreamingError> {
        let mut prompt_token_id_of_each_store_row = Vec::new();

        rendered
            .iter()
            .map(
                |DecisionRowsRequest {
                     shared_prefix_token_ids,
                     first_row,
                     later_rows,
                 }| {
                    Self::append_store_rows_for_token_ids(
                        &mut prompt_token_id_of_each_store_row,
                        shared_prefix_token_ids,
                    )
                    .and_then(|shared_prefix_token_ids| {
                        Self::append_store_rows_for_decision_row(
                            &mut prompt_token_id_of_each_store_row,
                            first_row,
                        )
                        .and_then(|first_row| {
                            later_rows
                                .iter()
                                .map(|row| {
                                    Self::append_store_rows_for_decision_row(
                                        &mut prompt_token_id_of_each_store_row,
                                        row,
                                    )
                                })
                                .collect::<Result<Vec<DecisionRow>, _>>()
                                .map(|later_rows| DecisionRowsRequest {
                                    shared_prefix_token_ids,
                                    first_row,
                                    later_rows,
                                })
                        })
                    })
                },
            )
            .collect::<Result<Vec<DecisionRowsRequest>, CudaSingleLayerStreamingError>>()
            .map(|store_row_requests| Self {
                store_row_requests,
                prompt_token_id_of_each_store_row,
            })
    }

    fn append_store_rows_for_decision_row(
        prompt_token_id_of_each_store_row: &mut Vec<u32>,
        DecisionRow {
            suffix_token_ids,
            readout,
        }: &DecisionRow,
    ) -> Result<DecisionRow, CudaSingleLayerStreamingError> {
        Self::append_store_rows_for_token_ids(prompt_token_id_of_each_store_row, suffix_token_ids)
            .map(|suffix_token_ids| DecisionRow {
                suffix_token_ids,
                readout: readout.clone(),
            })
    }

    fn append_store_rows_for_token_ids(
        prompt_token_id_of_each_store_row: &mut Vec<u32>,
        token_ids: &[u32],
    ) -> Result<Vec<u32>, CudaSingleLayerStreamingError> {
        let first_row = prompt_token_id_of_each_store_row.len();
        let row_count = first_row.saturating_add(token_ids.len());

        u32::try_from(row_count)
            .map_err(CudaSingleLayerStreamingError::ActivationRowsExceedU32)
            .and_then(|_| {
                u32::try_from(first_row)
                    .map_err(CudaSingleLayerStreamingError::ActivationRowsExceedU32)
            })
            .map(|first_row| {
                prompt_token_id_of_each_store_row.extend_from_slice(token_ids);

                (first_row..).take(token_ids.len()).collect()
            })
    }
}
