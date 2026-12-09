use std::path::PathBuf;

use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;

use crate::checkpoint_file_path::CheckpointFilePath;
use crate::checkpoint_file_paths_error::CheckpointFilePathsError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFilePaths {
    pub files: Vec<CheckpointFilePath>,
}

impl CheckpointFilePaths {
    #[must_use]
    pub fn paths_for_role(&self, role: CheckpointFileRole) -> Vec<PathBuf> {
        self.files
            .iter()
            .filter(
                |&&CheckpointFilePath {
                     role: file_role, ..
                 }| file_role == role,
            )
            .map(|CheckpointFilePath { path, .. }| path.clone())
            .collect()
    }

    /// # Errors
    ///
    /// Returns [`CheckpointFilePathsError::RoleNotExactlyOneFile`] when the files hold no file of the role or more than one.
    pub fn single_path_for_role(
        &self,
        role: CheckpointFileRole,
    ) -> Result<PathBuf, CheckpointFilePathsError> {
        let paths = self.paths_for_role(role);
        let not_exactly_one_file = CheckpointFilePathsError::RoleNotExactlyOneFile {
            role,
            file_count: paths.len(),
        };

        <[PathBuf; 1]>::try_from(paths)
            .ok()
            .ok_or(not_exactly_one_file)
            .map(|[path]| path)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;

    use super::CheckpointFilePaths;
    use crate::checkpoint_file_path::CheckpointFilePath;
    use crate::checkpoint_file_paths_error::CheckpointFilePathsError;

    fn shard_paths() -> CheckpointFilePaths {
        CheckpointFilePaths {
            files: ["first.safetensors", "second.safetensors"]
                .map(|path| CheckpointFilePath {
                    role: CheckpointFileRole::WeightsShard,
                    path: PathBuf::from(path),
                })
                .to_vec(),
        }
    }

    #[test]
    fn paths_for_role_keep_the_order_of_the_files() {
        assert_eq!(
            shard_paths().paths_for_role(CheckpointFileRole::WeightsShard),
            [
                PathBuf::from("first.safetensors"),
                PathBuf::from("second.safetensors")
            ]
        );
    }

    #[test]
    fn role_held_by_one_file_resolves_to_its_path() {
        assert_eq!(
            CheckpointFilePaths {
                files: vec![CheckpointFilePath {
                    role: CheckpointFileRole::Tokenizer,
                    path: PathBuf::from("tokenizer.json"),
                }],
            }
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .unwrap(),
            PathBuf::from("tokenizer.json")
        );
    }

    #[test]
    fn role_held_by_two_files_has_no_single_path() {
        assert!(matches!(
            shard_paths().single_path_for_role(CheckpointFileRole::WeightsShard),
            Err(CheckpointFilePathsError::RoleNotExactlyOneFile {
                role: CheckpointFileRole::WeightsShard,
                file_count: 2,
            })
        ));
    }
}
