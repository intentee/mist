use serde::Deserialize;

use crate::kev_suite_description::KevSuiteDescription;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct KevSuiteYesOrNoCriteria {
    #[serde(rename = "true")]
    pub yes_description: KevSuiteDescription,
    #[serde(rename = "false")]
    pub no_description: KevSuiteDescription,
}
