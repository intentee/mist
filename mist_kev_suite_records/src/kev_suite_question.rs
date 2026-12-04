use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::kev_suite_description::KevSuiteDescription;
use crate::kev_suite_entries::KevSuiteEntries;
use crate::kev_suite_text::KevSuiteText;
use crate::kev_suite_yes_or_no_criteria::KevSuiteYesOrNoCriteria;

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum KevSuiteQuestion {
    Choice {
        instructions: KevSuiteText,
        criteria: KevSuiteEntries<KevSuiteDescription>,
        label: String,
        src: IgnoredAny,
    },
    #[serde(rename = "noul")]
    YesOrNo {
        instructions: KevSuiteText,
        criteria: Option<KevSuiteYesOrNoCriteria>,
        label: bool,
        src: IgnoredAny,
    },
    Score {
        instructions: KevSuiteText,
        criteria: Vec<KevSuiteText>,
        label: usize,
        src: IgnoredAny,
    },
}
