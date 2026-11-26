use serde_json::Value;
use serde_json::json;

#[must_use]
pub fn support_ticket_decision_request() -> Value {
    json!({
        "state": "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
        "questions": [
            {
                "name": "route",
                "instructions": "Which team should handle this request?",
                "kind": {"choice": {"options": [
                    {"key": "returns", "description": {"text": "Refunds, replacements and damaged deliveries"}},
                    {"key": "billing", "description": {"text": "Payments, invoices and charges"}},
                    {"key": "technical", "description": {"text": "Product setup and faults"}}
                ]}}
            },
            {
                "name": "receipt",
                "instructions": "Does the customer have a receipt?",
                "kind": {"yes_or_no": {"no_description": "absent", "yes_description": "absent"}}
            },
            {
                "name": "urgency",
                "instructions": "How urgent is this request?",
                "kind": {"score": {"levels": ["Routine", "Soon", "Today"]}}
            }
        ]
    })
}
