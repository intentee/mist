use serde::Serialize;

/// Structured failure detail attached when System-2 escalation fails while preserving the System-1 decision.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DecisionEscalationFailure {
    pub kind: &'static str,
    pub message: String,
}

impl DecisionEscalationFailure {
    /// Builds a structured failure when the closing pass produces no token.
    #[must_use]
    pub fn empty_closing_output() -> Self {
        Self {
            kind: "escalated_option_label_invalid",
            message: "closing pass produced no option label token".to_owned(),
        }
    }

    /// Builds a structured failure when escalated text after `</think>` does not match any valid option label.
    #[must_use]
    pub fn invalid_option_label(label_text: &str) -> Self {
        let label = label_text.trim();
        Self {
            kind: "escalated_option_label_invalid",
            message: format!(
                "escalated output label `{label}` does not match any valid option label"
            ),
        }
    }

    /// Builds a structured failure when the closing pass emits a token ID outside the valid option labels.
    #[must_use]
    pub fn unexpected_closing_token(token_id: u32) -> Self {
        Self {
            kind: "escalated_option_label_invalid",
            message: format!(
                "closing pass token id {token_id} does not match any valid option label"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::decision_escalation_failure::DecisionEscalationFailure;

    #[test]
    fn constructors_format_structured_failure_messages() {
        let empty = DecisionEscalationFailure::empty_closing_output();
        assert_eq!(empty.kind, "escalated_option_label_invalid");
        assert_eq!(empty.message, "closing pass produced no option label token");

        let invalid = DecisionEscalationFailure::invalid_option_label("  Z  ");
        assert_eq!(invalid.kind, "escalated_option_label_invalid");
        assert_eq!(
            invalid.message,
            "escalated output label `Z` does not match any valid option label"
        );

        let unexpected = DecisionEscalationFailure::unexpected_closing_token(999);
        assert_eq!(unexpected.kind, "escalated_option_label_invalid");
        assert_eq!(
            unexpected.message,
            "closing pass token id 999 does not match any valid option label"
        );
    }
}
