use std::fmt::Write;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision_codec_error::DecisionCodecError;
use crate::decision_invariance_mode::DecisionInvarianceMode;
use crate::decision_prompt_branch::DecisionPromptBranch;
use crate::decision_question_input::DecisionQuestionInput;
use crate::option_label_entry::OptionLabelEntry;
use crate::option_label_table::OptionLabelTable;

const SYSTEM_EVALUATOR_PROMPT: &str = "You are a precise decision evaluator. Choose the single best option label for the criterion based on the evidence. Respond with only the option label.";

/// Encodes System-1 decision questions into chat token sequences with page-aligned prefix checkpoints.
#[derive(Clone, Debug)]
pub struct DecisionPromptEncoder<TRenderer: ChatPromptRenderer> {
    pub chat_prompt_renderer: TRenderer,
    pub model_tokenizer: ModelTokenizer,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub fixed_text_token_ids: FixedTextTokenIds,
    pub label_table: OptionLabelTable,
    pub tokens_per_kv_page: NonZeroUsize,
}

impl<TRenderer: ChatPromptRenderer> DecisionPromptEncoder<TRenderer> {
    /// Encodes all `(question, permutation_order)` branches and assigns page-aligned explicit prefix checkpoints.
    ///
    /// # Errors
    ///
    /// Returns a [`DecisionCodecError`] when questions, options, scores, or tokenization are invalid.
    pub fn encode_decision_branches(
        &self,
        evidence: &str,
        questions: &[DecisionQuestionInput],
        mode: DecisionInvarianceMode,
    ) -> Result<Vec<DecisionPromptBranch>, DecisionCodecError> {
        if questions.is_empty() {
            return Err(DecisionCodecError::NoQuestions);
        }

        let evidence_probe_tokens = if questions.len() > 1 {
            Some(self.render_and_encode(
                &format!("# Evidence\n{evidence}\n\n"),
                ThinkingMode::Disabled,
            )?)
        } else {
            None
        };

        let mut branches = Vec::new();
        let page_tokens = self.tokens_per_kv_page.get();

        for (question_index, question) in questions.iter().enumerate() {
            let DecisionQuestionInput {
                criterion,
                options,
                option_scores,
            } = question;
            let entries = self
                .label_table
                .validated_entries(question_index, options.len())?;
            Self::validate_option_scores(question_index, options.len(), option_scores.as_deref())?;
            let option_label_token_ids = OptionLabelTable::option_label_token_ids(entries);

            let orders = mode.permutation_orders(options.len());
            let mut question_prompts = Vec::with_capacity(orders.len());
            for displayed_option_indices in &orders {
                let user_content = Self::format_user_content(
                    evidence,
                    criterion,
                    options,
                    displayed_option_indices,
                    entries,
                );
                let prompt_token_ids =
                    self.render_and_encode(&user_content, ThinkingMode::Disabled)?;
                question_prompts.push(prompt_token_ids);
            }

            let state_checkpoint =
                match (evidence_probe_tokens.as_deref(), question_prompts.first()) {
                    (Some(probe_tokens), Some(first_prompt)) => {
                        Self::page_aligned_common_prefix_token_count(
                            probe_tokens,
                            first_prompt,
                            page_tokens,
                            first_prompt.len(),
                        )
                    }
                    _ => 0,
                };
            let criterion_checkpoint = match (question_prompts.first(), question_prompts.get(1)) {
                (Some(first_prompt), Some(second_prompt)) => {
                    Self::page_aligned_common_prefix_token_count(
                        first_prompt,
                        second_prompt,
                        page_tokens,
                        first_prompt.len(),
                    )
                }
                _ => 0,
            };

            for (order_index, (displayed_option_indices, prompt_token_ids)) in
                orders.into_iter().zip(question_prompts).enumerate()
            {
                let mut explicit_snapshot_prefix_token_counts = Vec::new();
                if order_index == 0 {
                    if question_index == 0 && state_checkpoint > 0 {
                        explicit_snapshot_prefix_token_counts.push(state_checkpoint);
                    }
                    if criterion_checkpoint > state_checkpoint {
                        explicit_snapshot_prefix_token_counts.push(criterion_checkpoint);
                    }
                }
                branches.push(DecisionPromptBranch {
                    question_index,
                    displayed_option_indices,
                    prompt_token_ids,
                    explicit_snapshot_prefix_token_counts,
                    option_label_token_ids: Arc::clone(&option_label_token_ids),
                });
            }
        }

        Ok(branches)
    }

    /// Encodes a single question in thinking mode (`ThinkingMode::Enabled(ReasoningEffort::High)`) for low-confidence escalation.
    ///
    /// # Errors
    ///
    /// Returns a [`DecisionCodecError`] when options are invalid or chat rendering/tokenization fails.
    pub fn encode_escalation_prompt(
        &self,
        evidence: &str,
        question_index: usize,
        question: &DecisionQuestionInput,
    ) -> Result<Vec<u32>, DecisionCodecError> {
        let entries = self
            .label_table
            .validated_entries(question_index, question.options.len())?;
        self.encode_escalation_prompt_for_entries(evidence, question, entries)
    }

    /// Encodes an escalation prompt using already-validated label entries.
    ///
    /// # Errors
    ///
    /// Returns a [`DecisionCodecError`] when chat rendering or tokenization fails.
    pub fn encode_escalation_prompt_for_entries(
        &self,
        evidence: &str,
        DecisionQuestionInput {
            criterion, options, ..
        }: &DecisionQuestionInput,
        entries: &[OptionLabelEntry],
    ) -> Result<Vec<u32>, DecisionCodecError> {
        let identity: Vec<usize> = (0..options.len()).collect();
        let user_content =
            Self::format_user_content(evidence, criterion, options, &identity, entries);
        self.render_and_encode(
            &user_content,
            ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::High)),
        )
    }

    /// Builds an escalated thinking-mode Lark grammar constraining the final answer after `</think>` to valid option labels.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionCodecError::InsufficientOptions`] or [`DecisionCodecError::TooManyOptions`] when `option_count` is unsupported.
    pub fn escalation_grammar(
        &self,
        question_index: usize,
        option_count: usize,
    ) -> Result<OutputGrammar, DecisionCodecError> {
        let entries = self
            .label_table
            .validated_entries(question_index, option_count)?;
        Ok(Self::escalation_grammar_for_entries(entries))
    }

    /// Builds an escalated thinking-mode Lark grammar for already-validated label entries.
    #[must_use]
    pub fn escalation_grammar_for_entries(entries: &[OptionLabelEntry]) -> OutputGrammar {
        let choices = Self::format_option_label_choices(entries);
        OutputGrammar::Lark {
            source: format!(
                "start: REASONING? </think> option_label\nREASONING: /(.|\\n)+/\noption_label: {choices}"
            ),
        }
    }

    /// Builds a label-only Lark grammar constraining output to one valid option label for already-validated label entries.
    #[must_use]
    pub fn option_label_grammar_for_entries(entries: &[OptionLabelEntry]) -> OutputGrammar {
        let choices = Self::format_option_label_choices(entries);
        OutputGrammar::Lark {
            source: format!("start: option_label\noption_label: {choices}"),
        }
    }

    fn format_option_label_choices(entries: &[OptionLabelEntry]) -> String {
        let mut choices = String::new();
        for (index, OptionLabelEntry { label, .. }) in entries.iter().enumerate() {
            if index > 0 {
                choices.push_str(" | ");
            }
            let _: Result<(), _> = write!(&mut choices, "\"{label}\"");
        }
        choices
    }

    fn format_user_content(
        evidence: &str,
        criterion: &str,
        options: &[String],
        displayed_option_indices: &[usize],
        entries: &[OptionLabelEntry],
    ) -> String {
        let mut rendered = String::with_capacity(
            evidence
                .len()
                .saturating_add(criterion.len())
                .saturating_add(128),
        );
        rendered.push_str("# Evidence\n");
        rendered.push_str(evidence);
        rendered.push_str("\n\n# Criterion\n");
        rendered.push_str(criterion);
        rendered.push_str("\n\n# Options\n");
        for (OptionLabelEntry { label, .. }, option_text) in entries.iter().zip(
            displayed_option_indices
                .iter()
                .filter_map(|&index| options.get(index)),
        ) {
            rendered.push_str(label);
            rendered.push_str(". ");
            rendered.push_str(option_text);
            rendered.push('\n');
        }
        rendered.push_str("\nAnswer with only the single option label:");
        rendered
    }

    fn page_aligned_common_prefix_token_count(
        left: &[u32],
        right: &[u32],
        page_tokens: usize,
        prompt_length: usize,
    ) -> usize {
        let shared = left
            .iter()
            .zip(right)
            .take_while(|&(&left_token, &right_token)| left_token == right_token)
            .count();
        let max_checkpoint = prompt_length.saturating_sub(1);
        let bounded = shared.min(max_checkpoint);
        bounded
            .checked_div(page_tokens)
            .unwrap_or(0)
            .saturating_mul(page_tokens)
    }

    fn render_and_encode(
        &self,
        user_content: &str,
        thinking_mode: ThinkingMode,
    ) -> Result<Vec<u32>, DecisionCodecError> {
        let messages = [
            ChatMessage::System {
                content: SYSTEM_EVALUATOR_PROMPT.to_owned(),
            },
            ChatMessage::User {
                content: user_content.to_owned(),
            },
        ];
        let prompt = self
            .chat_prompt_renderer
            .render_with_generation_prompt(&messages, &[], thinking_mode)
            .map_err(|error| DecisionCodecError::ChatPromptRendering {
                reason: error.to_string(),
            })?;
        prompt
            .encode(
                &self.model_tokenizer,
                &self.chat_marker_token_ids,
                &self.fixed_text_token_ids,
            )
            .map_err(DecisionCodecError::ChatPromptEncoding)
    }

    fn validate_option_scores(
        question_index: usize,
        option_count: usize,
        option_scores: Option<&[f64]>,
    ) -> Result<(), DecisionCodecError> {
        if let Some(scores) = option_scores {
            if scores.len() != option_count {
                return Err(DecisionCodecError::InvalidOptionScoreCount {
                    question_index,
                    score_count: scores.len(),
                    option_count,
                });
            }
            if scores.iter().any(|score| !score.is_finite()) {
                return Err(DecisionCodecError::NonFiniteOptionScore { question_index });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::error::Error;
    use std::fmt;
    use std::num::NonZeroUsize;
    use std::slice;

    use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
    use mist_chat_prompt::chat_message::ChatMessage;
    use mist_chat_prompt::chat_prompt::ChatPrompt;
    use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
    use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
    use mist_chat_prompt::thinking_mode::ThinkingMode;
    use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
    use mist_token_constraint::output_grammar::OutputGrammar;
    use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
    use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
    use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
    use mist_tool_call::tool_declaration::ToolDeclaration;

    use super::DecisionPromptEncoder;
    use crate::decision_codec_error::DecisionCodecError;
    use crate::decision_invariance_mode::DecisionInvarianceMode;
    use crate::decision_question_input::DecisionQuestionInput;
    use crate::option_label_table::OptionLabelTable;

    fn test_encoder() -> DecisionPromptEncoder<QwenChatPromptRenderer> {
        let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
        let mut memo = MemoizingTokenizer::new(&opened.model_tokenizer);
        let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memo);
        let fixed_text_token_ids =
            FixedTextTokenIds::new(&QwenChatPromptRenderer.fixed_texts(), &mut memo);
        let label_table = OptionLabelTable::from_tokenizer(&opened.model_tokenizer).unwrap();
        DecisionPromptEncoder {
            chat_prompt_renderer: QwenChatPromptRenderer,
            model_tokenizer: opened.model_tokenizer,
            chat_marker_token_ids,
            fixed_text_token_ids,
            label_table,
            tokens_per_kv_page: NonZeroUsize::new(64).unwrap(),
        }
    }

    #[derive(Debug)]
    struct RenderFailure;

    impl fmt::Display for RenderFailure {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("forced render failure")
        }
    }

    impl Error for RenderFailure {}

    struct FailOnCallRenderer {
        fail_on_call: usize,
        calls: Cell<usize>,
    }

    impl ChatPromptRenderer for FailOnCallRenderer {
        type Error = RenderFailure;

        fn fixed_texts(&self) -> Vec<&'static str> {
            QwenChatPromptRenderer.fixed_texts()
        }

        fn render_with_generation_prompt(
            &self,
            messages: &[ChatMessage],
            tool_declarations: &[ToolDeclaration],
            thinking_mode: ThinkingMode,
        ) -> Result<ChatPrompt, Self::Error> {
            let call = self.calls.get();
            self.calls.set(call.saturating_add(1));
            if call == self.fail_on_call {
                Err(RenderFailure)
            } else {
                QwenChatPromptRenderer
                    .render_with_generation_prompt(messages, tool_declarations, thinking_mode)
                    .map_err(|_| RenderFailure)
            }
        }
    }

    #[test]
    fn encodes_balanced_branches_with_page_aligned_checkpoints_and_validates_inputs() {
        let encoder = test_encoder();
        let long_state = "evidence token ".repeat(40);
        let questions = vec![
            DecisionQuestionInput {
                criterion: "Select the highest priority issue with complete detail.".repeat(5),
                options: vec!["First".to_owned(), "Second".to_owned(), "Third".to_owned()],
                option_scores: Some(vec![0.0, 0.5, 1.0]),
            },
            DecisionQuestionInput {
                criterion: "Second criterion".to_owned(),
                options: vec!["Yes".to_owned(), "No".to_owned()],
                option_scores: None,
            },
        ];

        let branches = encoder
            .encode_decision_branches(&long_state, &questions, DecisionInvarianceMode::Balanced)
            .unwrap();
        assert_eq!(branches.len(), 4);
        assert!(
            branches
                .first()
                .unwrap()
                .explicit_snapshot_prefix_token_counts
                .iter()
                .all(|&offset| offset > 0 && offset.is_multiple_of(64))
        );
        assert_eq!(
            branches
                .get(1)
                .unwrap()
                .explicit_snapshot_prefix_token_counts
                .len(),
            0
        );

        let escalation_tokens = encoder
            .encode_escalation_prompt(&long_state, 0, questions.first().unwrap())
            .unwrap();
        assert!(escalation_tokens.len() > 1);

        let grammar = encoder.escalation_grammar(0, 3).unwrap();
        assert!(matches!(
            grammar,
            OutputGrammar::Lark { source } if source.contains("\"A\" | \"B\" | \"C\"")
        ));

        let label_only_grammar =
            DecisionPromptEncoder::<QwenChatPromptRenderer>::option_label_grammar_for_entries(
                encoder.label_table.entries_for_count(3).unwrap(),
            );
        assert_eq!(
            label_only_grammar,
            OutputGrammar::Lark {
                source: "start: option_label\noption_label: \"A\" | \"B\" | \"C\"".to_owned(),
            }
        );
    }

    #[test]
    fn rejects_invalid_questions_options_and_scores() {
        let encoder = test_encoder();
        assert!(matches!(
            encoder.encode_decision_branches("s", &[], DecisionInvarianceMode::Fast),
            Err(DecisionCodecError::NoQuestions)
        ));
        assert!(matches!(
            encoder.escalation_grammar(0, 1),
            Err(DecisionCodecError::InsufficientOptions { .. })
        ));
        assert!(matches!(
            encoder.escalation_grammar(0, 30),
            Err(DecisionCodecError::TooManyOptions { .. })
        ));
        assert!(matches!(
            encoder.encode_decision_branches(
                "s",
                &[DecisionQuestionInput {
                    criterion: "c".to_owned(),
                    options: vec!["a".to_owned(), "b".to_owned()],
                    option_scores: Some(vec![1.0]),
                }],
                DecisionInvarianceMode::Fast,
            ),
            Err(DecisionCodecError::InvalidOptionScoreCount { .. })
        ));
        assert!(matches!(
            encoder.encode_decision_branches(
                "s",
                &[DecisionQuestionInput {
                    criterion: "c".to_owned(),
                    options: vec!["a".to_owned(), "b".to_owned()],
                    option_scores: Some(vec![1.0, f64::NAN]),
                }],
                DecisionInvarianceMode::Fast,
            ),
            Err(DecisionCodecError::NonFiniteOptionScore { .. })
        ));
        assert!(matches!(
            encoder.encode_decision_branches(
                "s",
                &[DecisionQuestionInput {
                    criterion: "c".to_owned(),
                    options: vec!["only".to_owned()],
                    option_scores: None,
                }],
                DecisionInvarianceMode::Fast,
            ),
            Err(DecisionCodecError::InsufficientOptions { .. })
        ));
        assert!(matches!(
            encoder.encode_escalation_prompt(
                "s",
                0,
                &DecisionQuestionInput {
                    criterion: "c".to_owned(),
                    options: vec!["only".to_owned()],
                    option_scores: None,
                },
            ),
            Err(DecisionCodecError::InsufficientOptions { .. })
        ));
    }

    #[test]
    fn surfaces_chat_rendering_and_encoding_errors() {
        let base = test_encoder();
        let valid_question = DecisionQuestionInput {
            criterion: "c".to_owned(),
            options: vec!["a".to_owned(), "b".to_owned()],
            option_scores: None,
        };
        let fail_first = DecisionPromptEncoder {
            chat_prompt_renderer: FailOnCallRenderer {
                fail_on_call: 0,
                calls: Cell::new(0),
            },
            model_tokenizer: base.model_tokenizer.clone(),
            chat_marker_token_ids: base.chat_marker_token_ids,
            fixed_text_token_ids: base.fixed_text_token_ids.clone(),
            label_table: base.label_table.clone(),
            tokens_per_kv_page: base.tokens_per_kv_page,
        };
        assert!(matches!(
            fail_first.encode_decision_branches(
                "s",
                &[valid_question.clone(), valid_question.clone()],
                DecisionInvarianceMode::Fast,
            ),
            Err(DecisionCodecError::ChatPromptRendering { .. })
        ));

        let fail_second = DecisionPromptEncoder {
            chat_prompt_renderer: FailOnCallRenderer {
                fail_on_call: 1,
                calls: Cell::new(0),
            },
            model_tokenizer: base.model_tokenizer,
            chat_marker_token_ids: base.chat_marker_token_ids,
            fixed_text_token_ids: base.fixed_text_token_ids,
            label_table: base.label_table,
            tokens_per_kv_page: base.tokens_per_kv_page,
        };
        assert_eq!(
            fail_second
                .encode_decision_branches(
                    "s",
                    slice::from_ref(&valid_question),
                    DecisionInvarianceMode::Fast,
                )
                .unwrap()
                .len(),
            1
        );
        assert!(matches!(
            fail_second.encode_decision_branches(
                "s",
                slice::from_ref(&valid_question),
                DecisionInvarianceMode::Fast,
            ),
            Err(DecisionCodecError::ChatPromptRendering { .. })
        ));
    }
}
