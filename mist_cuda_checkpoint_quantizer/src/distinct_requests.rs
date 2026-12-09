use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::Hash;

#[derive(Debug, Eq, PartialEq)]
pub struct DistinctRequests<TRequest> {
    pub requests: Vec<TRequest>,
    pub request_index_of_each_occurrence: Vec<usize>,
}

impl<TRequest: Clone + Eq + Hash> DistinctRequests<TRequest> {
    #[must_use]
    pub fn deduplicated(request_of_each_occurrence: Vec<TRequest>) -> Self {
        let mut request_index_of_each_distinct_request = HashMap::new();
        let mut requests = Vec::new();
        let request_index_of_each_occurrence = request_of_each_occurrence
            .into_iter()
            .map(
                |request| match request_index_of_each_distinct_request.entry(request) {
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
            request_index_of_each_occurrence,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_tokenized_decision_request::decision_row::DecisionRow;
    use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
    use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

    use super::DistinctRequests;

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
    fn occurrences_of_one_request_share_its_index() {
        assert_eq!(
            DistinctRequests::deduplicated(vec![
                rows_request(vec![1, 2]),
                rows_request(vec![3]),
                rows_request(vec![1, 2]),
            ]),
            DistinctRequests {
                requests: vec![rows_request(vec![1, 2]), rows_request(vec![3])],
                request_index_of_each_occurrence: vec![0, 1, 0],
            }
        );
    }
}
