use crate::torch_archive_fixture_error::TorchArchiveFixtureError;

pub struct PickleBytes {
    pub bytes: Result<Vec<u8>, TorchArchiveFixtureError>,
}

impl Default for PickleBytes {
    fn default() -> Self {
        Self {
            bytes: Ok(Vec::new()),
        }
    }
}

impl PickleBytes {
    #[must_use]
    pub fn bin_float(self, value: f64) -> Self {
        self.opcode(b'G').raw(&value.to_be_bytes())
    }

    #[must_use]
    pub fn bin_int(self, value: i32) -> Self {
        self.opcode(b'J').raw(&value.to_le_bytes())
    }

    #[must_use]
    pub fn bin_int1(self, value: u8) -> Self {
        self.opcode(b'K').raw(&[value])
    }

    #[must_use]
    pub fn bin_int2(self, value: u16) -> Self {
        self.opcode(b'M').raw(&value.to_le_bytes())
    }

    #[must_use]
    pub fn bin_unicode(self, text: &str) -> Self {
        Self {
            bytes: u32::try_from(text.len())
                .map_err(TorchArchiveFixtureError::PickleStringTooLong)
                .and_then(|length| {
                    self.opcode(b'X')
                        .raw(&length.to_le_bytes())
                        .raw(text.as_bytes())
                        .bytes
                }),
        }
    }

    #[must_use]
    pub fn global(self, module: &str, name: &str) -> Self {
        self.opcode(b'c')
            .raw(module.as_bytes())
            .raw(b"\n")
            .raw(name.as_bytes())
            .raw(b"\n")
    }

    #[must_use]
    pub fn opcode(self, opcode: u8) -> Self {
        self.raw(&[opcode])
    }

    #[must_use]
    pub fn raw(self, bytes: &[u8]) -> Self {
        Self {
            bytes: self.bytes.map(|mut encoded| {
                encoded.extend(bytes);

                encoded
            }),
        }
    }
}
