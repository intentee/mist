/// The prefix of the sibling directory files are staged in before the directory is renamed into place: the leading dot keeps the unfinished directory out of plain directory listings, and `tempfile` appends a random suffix so that concurrent runs never share a directory.
pub const STAGING_DIRECTORY_PREFIX: &str = ".mist-staging-";
