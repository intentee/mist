use std::collections::BTreeSet;
use std::sync::Arc;

use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_token_byte_table::token_byte_table::TokenByteTable;

use crate::chat_token_restrictions::ChatTokenRestrictions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChatControlTokenMask {
    all_control_disallowed: Arc<BTreeSet<u32>>,
    content_disallowed: Arc<BTreeSet<u32>>,
    reasoning_disallowed: Arc<BTreeSet<u32>>,
    think_end_token_id: u32,
}

impl ChatControlTokenMask {
    #[must_use]
    pub fn new(
        token_byte_table: &TokenByteTable,
        end_of_generation_token_ids: &BTreeSet<u32>,
        think_end_token_id: u32,
    ) -> Self {
        let all_control: BTreeSet<u32> = token_byte_table.control_token_ids().into_iter().collect();
        let content_disallowed: BTreeSet<u32> = all_control
            .iter()
            .copied()
            .filter(|token_id| !end_of_generation_token_ids.contains(token_id))
            .collect();
        let mut reasoning_disallowed = content_disallowed.clone();

        reasoning_disallowed.remove(&think_end_token_id);

        Self {
            all_control_disallowed: Arc::new(all_control),
            content_disallowed: Arc::new(content_disallowed),
            reasoning_disallowed: Arc::new(reasoning_disallowed),
            think_end_token_id,
        }
    }

    #[must_use]
    pub(crate) fn all_control_disallowed(&self) -> Arc<BTreeSet<u32>> {
        Arc::clone(&self.all_control_disallowed)
    }

    #[must_use]
    pub(crate) fn for_unconstrained_chat(
        &self,
        thinking_mode: ThinkingMode,
    ) -> ChatTokenRestrictions {
        match thinking_mode {
            ThinkingMode::Disabled => ChatTokenRestrictions {
                disallowed_token_ids: Arc::clone(&self.content_disallowed),
                single_use_token_ids: BTreeSet::new(),
            },
            ThinkingMode::Enabled(_) => ChatTokenRestrictions {
                disallowed_token_ids: Arc::clone(&self.reasoning_disallowed),
                single_use_token_ids: BTreeSet::from([self.think_end_token_id]),
            },
        }
    }
}
