use std::error::Error;
use std::iter;

/// Formats an error and its `source()` chain separated by `": "`, omitting any source whose
/// text is already included by an outer link (such as `axum`'s `JsonRejection`).
#[must_use]
pub fn error_chain_message(error: &(dyn Error + 'static)) -> String {
    let mut combined = String::new();

    for cause in iter::successors(Some(error), |&cause| cause.source()) {
        let text = cause.to_string();
        if text.is_empty() || combined.contains(&text) {
            continue;
        }
        if !combined.is_empty() {
            combined.push_str(": ");
        }
        combined.push_str(&text);
    }

    combined
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::fmt;

    use super::error_chain_message;

    #[derive(Debug)]
    struct LeafError(&'static str);

    impl fmt::Display for LeafError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.0)
        }
    }

    impl Error for LeafError {}

    #[derive(Debug)]
    struct WrapperError {
        message: &'static str,
        source: LeafError,
    }

    impl fmt::Display for WrapperError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.message)
        }
    }

    impl Error for WrapperError {
        fn source(&self) -> Option<&(dyn Error + 'static)> {
            Some(&self.source)
        }
    }

    #[test]
    fn distinct_sources_are_joined_and_redundant_sources_are_deduplicated() {
        let distinct = WrapperError {
            message: "outer failure",
            source: LeafError("inner detail"),
        };
        assert_eq!(
            error_chain_message(&distinct),
            "outer failure: inner detail"
        );

        let duplicated = WrapperError {
            message: "wrapper: inner detail",
            source: LeafError("inner detail"),
        };
        assert_eq!(error_chain_message(&duplicated), "wrapper: inner detail");
    }
}
