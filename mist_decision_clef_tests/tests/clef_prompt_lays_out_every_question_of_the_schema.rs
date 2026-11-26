use mist_decision::decision_codec::DecisionCodec;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

#[test]
fn clef_prompt_lays_out_every_question_of_the_schema() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();
    let tokenizer =
        &ModelTokenizer::new(&TokenizerJson::read(&tiny_byte_level_tokenizer_path()).unwrap())
            .unwrap();
    let marker = |token: &str| vec![tokenizer.token_id(token).unwrap()];
    let text = |text: &str| tokenizer.encode(text).unwrap();
    let RenderedRound {
        rows_request,
        pending_round,
    } = tiny_clef
        .decision_codec
        .render_decision_rows(&request_with_every_question_kind())
        .unwrap();
    let schema_segments = [
        "\n\nSCHEMA FIELDS:\n",
        "\nFIELD 1\nID: team\nTYPE: choice\nINSTRUCTION: ",
        "Who?",
        "\nALLOWED OPTIONS:\n",
        "OPTION 1: ",
        "{\"option_id\":\"billing\"}",
        "\n",
        "OPTION 2: ",
        "{\"description\":\"parcels\",\"option_id\":\"shipping\"}",
        "\n",
        "END FIELD\n",
        "\nFIELD 2\nID: angry\nTYPE: noul\nINSTRUCTION: ",
        "angry",
        "\nALLOWED OPTIONS:\n",
        "OPTION 1: ",
        "{\"description\":\"loud\",\"option_id\":\"true\"}",
        "\n",
        "OPTION 2: ",
        "{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}",
        "\n",
        "END FIELD\n",
        "\nFIELD 3\nID: calm\nTYPE: noul\nINSTRUCTION: ",
        "Calm?",
        "\nALLOWED OPTIONS:\n",
        "OPTION 1: ",
        "{\"description\":\"The proposition is true or the answer is yes.\",\"option_id\":\"true\"}",
        "\n",
        "OPTION 2: ",
        "{\"description\":\"tense\",\"option_id\":\"false\"}",
        "\n",
        "END FIELD\n",
        "\nFIELD 4\nID: urgency\nTYPE: score\nINSTRUCTION: ",
        "When?",
        "\nALLOWED OPTIONS:\n",
        "OPTION 1: ",
        "{\"description\":\"low\",\"option_id\":\"0\"}",
        "\n",
        "OPTION 2: ",
        "{\"description\":\"high\",\"option_id\":\"1\"}",
        "\n",
        "END FIELD\n",
    ]
    .map(text)
    .concat();
    assert_eq!(
        pending_round.token_ids,
        [
            marker("<|im_start|>"),
            text("system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options."),
            marker("<|im_end|>"),
            text("\n"),
            marker("<|im_start|>"),
            text("user\nSTATE:\n"),
            text("late"),
            schema_segments,
            text("\n"),
            marker("<|im_end|>"),
            text("\n"),
            marker("<|im_start|>"),
            text("assistant\n"),
            marker("<think>"),
            text("\n\n"),
            marker("</think>"),
            text("\n\nJOINT SCHEMA DECISIONS:"),
        ]
        .concat()
    );
    assert_eq!(
        rows_request,
        DecisionRowsRequest {
            shared_prefix_token_ids: Vec::new(),
            first_row: DecisionRow {
                suffix_token_ids: pending_round.token_ids.clone(),
                readout: DecisionRowReadout::FinalHiddenStates {
                    suffix_token_offsets: (0..pending_round.token_ids.len()).collect(),
                },
            },
            later_rows: Vec::new(),
        }
    );
}
