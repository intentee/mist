use std::collections::HashMap;
use std::collections::hash_map::Entry;

use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[derive(Debug, Eq, PartialEq)]
pub struct DistinctRowsRequests {
    pub requests: Vec<DecisionRowsRequest>,
    pub request_index_of_each_record: Vec<usize>,
}

impl DistinctRowsRequests {
    #[must_use]
    pub fn of_each_record(rows_request_of_each_record: Vec<DecisionRowsRequest>) -> Self {
        let mut request_index_of_each_distinct_request = HashMap::new();
        let mut requests = Vec::new();
        let request_index_of_each_record = rows_request_of_each_record
            .into_iter()
            .map(
                |rows_request| match request_index_of_each_distinct_request.entry(rows_request) {
                    Entry::Occupied(occupied) => *occupied.get(),
                    Entry::Vacant(vacant) => {
                        let request_index = requests.len();

                        requests.push(vacant.key().clone());
                        vacant.insert(request_index);

                        request_index
                    }
                },
            )
            .collect();

        Self {
            requests,
            request_index_of_each_record,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_decision_rows::decision_row::DecisionRow;
    use mist_decision_rows::decision_row_readout::DecisionRowReadout;
    use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

    use super::DistinctRowsRequests;

    fn rows_request(shared_prefix_token_ids: Vec<u32>) -> DecisionRowsRequest {
        DecisionRowsRequest {
            shared_prefix_token_ids,
            first_row: DecisionRow {
                suffix_token_ids: vec![7],
                readout: DecisionRowReadout::FinalHiddenStates {
                    row_token_offsets: vec![0],
                },
            },
            later_rows: Vec::new(),
        }
    }

    #[test]
    fn records_rendering_to_one_request_share_its_index() {
        assert_eq!(
            DistinctRowsRequests::of_each_record(vec![
                rows_request(vec![1, 2]),
                rows_request(vec![3]),
                rows_request(vec![1, 2]),
            ]),
            DistinctRowsRequests {
                requests: vec![rows_request(vec![1, 2]), rows_request(vec![3])],
                request_index_of_each_record: vec![0, 1, 0],
            }
        );
    }
}
