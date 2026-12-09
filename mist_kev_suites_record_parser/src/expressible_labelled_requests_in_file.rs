use std::fs;
use std::path::Path;

use crate::expressible_labelled_requests::expressible_labelled_requests;
use crate::kev_suite_records_error::KevSuiteRecordsError;
use crate::labelled_decision_request::LabelledDecisionRequest;

/// # Errors
///
/// Returns the [`KevSuiteRecordsError`] of a records file that cannot be read, of a line that is not a Kev-suite record, or of a record labelled outside its options.
pub fn expressible_labelled_requests_in_file(
    path: &Path,
) -> Result<Vec<LabelledDecisionRequest>, KevSuiteRecordsError> {
    fs::read_to_string(path)
        .map_err(|source| KevSuiteRecordsError::RecordsFileNotRead {
            path: path.to_path_buf(),
            source,
        })
        .and_then(|jsonl| expressible_labelled_requests(&jsonl))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::expressible_labelled_requests_in_file;
    use crate::kev_suite_records_error::KevSuiteRecordsError;

    #[test]
    fn records_of_an_absent_file_are_not_read() {
        let absent_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("absent.jsonl");
        let records = expressible_labelled_requests_in_file(&absent_path);

        assert!(
            matches!(
                &records,
                Err(KevSuiteRecordsError::RecordsFileNotRead { path, .. }) if *path == absent_path
            ),
            "{records:?}"
        );
    }
}
