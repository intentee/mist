use std::fs;

use tempfile::TempDir;

use mist_decision_eval_metrics::decision_eval_observation::DecisionEvalObservation;
use mist_decision_eval_metrics::decision_eval_summary::DecisionEvalSummary;
use mist_decision_eval_runner::decision_dataset_loader::DecisionDatasetLoader;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;

#[model_trial(fixture = Checkpoint)]
fn decision_dataset_loader_and_eval_metrics_parse_all_three_schemas(_: &ProvisionedCheckpoint) {
    let temp = TempDir::new();
    assert!(temp.is_ok(), "tempdir creation failed: {temp:?}");
    if let Ok(dir) = temp {
        let jev_path = dir.path().join("jev.jsonl");
        let kev_path = dir.path().join("kev.jsonl");
        let eikos_path = dir.path().join("eikos.jsonl");
        assert!(fs::write(
            &jev_path,
            concat!(
                "{\"id\":\"j1\",\"group\":\"g1\",\"expected\":\"yes\",\"labels\":[\"no\",\"yes\"],\"state\":\"s\",\"question\":{\"type\":\"noul\",\"instructions\":\"ok?\",\"criteria\":{\"false\":\"no\",\"true\":\"yes\"}}}\n",
                "{\"id\":\"j2\",\"group\":\"g2\",\"expected\":1,\"labels\":[\"0\",\"1\",\"2\"],\"state\":\"s\",\"question\":{\"type\":\"score\",\"instructions\":\"rate\",\"criteria\":[\"none\",\"low\",\"high\"]}}\n"
            )
        ).is_ok());
        assert!(fs::write(
            &kev_path,
            concat!(
                "{\"state\":\"s\",\"questions\":{\"q\":{\"instructions\":\"pick\",\"label\":\"abstain\",\"criteria\":{\"a\":\"A\",\"abstain\":\"Unknown\"}}},\"_meta\":{\"id\":\"k1\",\"group_id\":\"kg\",\"split\":\"test\",\"facts\":{\"insufficient_key\":\"abstain\"}}}\n",
                "{\"state\":\"s\",\"questions\":{\"ok\":{\"type\":\"noul\",\"instructions\":\"valid?\",\"label\":false}},\"_meta\":{\"id\":\"k2\",\"group_id\":\"kg2\",\"split\":\"test\"}}\n"
            )
        ).is_ok());
        assert!(fs::write(
            &eikos_path,
            "{\"id\":\"e1\",\"state\":\"s\",\"instructions\":\"pick\",\"expected\":\"a\",\"options\":[{\"label\":\"a\",\"description\":\"A\"},{\"label\":\"b\",\"description\":\"B\"}],\"target_probs\":[0.8,0.2]}\n"
        ).is_ok());

        let jev = DecisionDatasetLoader::load_jevbench_jsonl(&jev_path);
        let kev = DecisionDatasetLoader::load_kev_jsonl(&kev_path, Some("test"), Some(10));
        let eikos = DecisionDatasetLoader::load_eikos_jsonl(&eikos_path, Some(10));
        assert!(
            matches!(&jev, Ok(items) if items.len() == 2 && items.first().is_some_and(|item| item.true_index == 1) && items.get(1).is_some_and(|item| item.true_index == 1 && item.option_scores == Some(vec![0.0, 1.0, 2.0])))
        );
        assert!(
            matches!(&kev, Ok(items) if items.len() == 2 && items.first().is_some_and(|item| item.abstention_option_index == Some(1)) && items.get(1).is_some_and(|item| item.true_index == 0))
        );
        assert!(
            matches!(&eikos, Ok(items) if items.len() == 1 && items.first().is_some_and(|item| item.soft_target_probabilities.is_some()))
        );

        let summary = DecisionEvalSummary::from_observations(&[DecisionEvalObservation {
            group_id: "g1".to_owned(),
            probabilities: vec![0.1, 0.9],
            predicted_index: 1,
            true_index: 1,
            confidence: 0.9,
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: Some(vec![0.1, 0.9]),
        }]);
        assert!(matches!(summary, Ok(val) if (val.accuracy - 1.0).abs() < 1e-12));
    }
}
