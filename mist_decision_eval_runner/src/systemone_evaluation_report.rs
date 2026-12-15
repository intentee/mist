use mist_decision_eval_metrics::decision_eval_observation::DecisionEvalObservation;
use mist_decision_eval_metrics::decision_eval_summary::DecisionEvalSummary;

/// Evaluation report pairing 9-axis metrics with raw observations for paired significance tests.
#[derive(Clone, Debug)]
pub struct SystemOneEvaluationReport {
    pub summary: DecisionEvalSummary,
    pub observations: Vec<DecisionEvalObservation>,
}
