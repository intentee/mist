pub struct UncompressedZipEntry {
    pub name: Vec<u8>,
    pub data: Vec<u8>,
}

impl UncompressedZipEntry {
    #[must_use]
    pub fn named(name: &str, data: &[u8]) -> Self {
        Self {
            name: name.as_bytes().to_vec(),
            data: data.to_vec(),
        }
    }

    #[must_use]
    pub fn torch_checkpoint(pickle_bytes: Vec<u8>, storages: Vec<Self>) -> Vec<Self> {
        [
            Self::named("head/byteorder", b"little"),
            Self {
                name: b"head/data.pkl".to_vec(),
                data: pickle_bytes,
            },
        ]
        .into_iter()
        .chain(storages)
        .collect()
    }
}
