use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;
use crate::safetensors_shard_header::SafetensorsShardHeader;

pub struct OpenedSafetensorsShard {
    pub header: SafetensorsShardHeader,
    pub file: Arc<File>,
}

impl OpenedSafetensorsShard {
    pub(crate) fn open(shard_path: &Path) -> Result<Self, SafetensorsCheckpointError> {
        let file = SafetensorsShardHeader::open_shard_file(shard_path)?;
        let header = SafetensorsShardHeader::read_from_open_file(shard_path, &file)?;

        Ok(Self {
            header,
            file: Arc::new(file),
        })
    }
}
