use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinnedCheckpointFileReference {
    pub owner: &'static str,
    pub repository_name: &'static str,
    pub commit_sha: &'static str,
    pub path_in_repository: &'static str,
}

impl Display for PinnedCheckpointFileReference {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        let Self {
            owner,
            repository_name,
            commit_sha,
            path_in_repository,
        } = self;

        write!(
            formatter,
            "{owner}/{repository_name}@{commit_sha}:{path_in_repository}"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::PinnedCheckpointFileReference;

    #[test]
    fn reference_names_the_repository_commit_and_path() {
        assert_eq!(
            PinnedCheckpointFileReference {
                owner: "owner",
                repository_name: "repository",
                commit_sha: "commit",
                path_in_repository: "directory/file.json",
            }
            .to_string(),
            "owner/repository@commit:directory/file.json"
        );
    }
}
