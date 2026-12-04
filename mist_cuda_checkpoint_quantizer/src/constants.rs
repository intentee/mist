/// The prefix of the sibling directory `mist quantize` writes a checkpoint into before it renames the directory into place: the leading dot keeps the unfinished checkpoint out of plain directory listings, and `tempfile` appends a random suffix so that concurrent runs never share a directory.
pub const TEMPORARY_CHECKPOINT_DIRECTORY_PREFIX: &str = ".mist-quantize-";
