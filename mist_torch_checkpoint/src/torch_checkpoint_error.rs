use std::io;
use std::num::TryFromIntError;
use std::path::PathBuf;
use std::string::FromUtf8Error;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TorchCheckpointError {
    #[error("the checkpoint archive {} cannot be read", path.display())]
    ArchiveNotReadable {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the archive's byte order is {byte_order:?}, but only \"little\" is supported")]
    ByteOrderUnsupported { byte_order: Vec<u8> },
    #[error("the pickle global {module}.{name} does not rebuild tensors")]
    PickleGlobalUnsupported { module: String, name: String },
    #[error("the pickle opcode {opcode:#04x} at offset {offset} finds no mark on the stack")]
    PickleMarkMissing { opcode: u8, offset: usize },
    #[error(
        "the pickle opcode {opcode:#04x} at offset {offset} reads the empty memo entry {memo_index}"
    )]
    PickleMemoEntryMissing {
        opcode: u8,
        offset: usize,
        memo_index: u8,
    },
    #[error(
        "the stack values the pickle opcode {opcode:#04x} at offset {offset} takes are not the ones that rebuild tensors"
    )]
    PickleStackValueUnexpected { opcode: u8, offset: usize },
    #[error("the pickle opcode {opcode:#04x} at offset {offset} does not rebuild tensors")]
    PickleOpcodeUnsupported { opcode: u8, offset: usize },
    #[error("the pickle uses protocol {protocol}, but only protocol 2 is supported")]
    PickleProtocolUnsupported { protocol: u8 },
    #[error("the pickle stops at offset {offset} with more than its result on the stack")]
    PickleStackNotEmptyAtStop { offset: usize },
    #[error("the pickle opcode {opcode:#04x} at offset {offset} finds too few values on the stack")]
    PickleStackUnderflow { opcode: u8, offset: usize },
    #[error("the pickle string of the opcode at offset {offset} is not UTF-8")]
    PickleStringNotUtf8 {
        offset: usize,
        #[source]
        source: FromUtf8Error,
    },
    #[error("the pickle continues for {trailing_byte_count} bytes after its stop opcode")]
    PickleTrailingBytes { trailing_byte_count: usize },
    #[error("the pickle ends inside the instruction at offset {offset}")]
    PickleTruncated { offset: usize },
    #[error(
        "the storage {key} holds {byte_length} bytes, not the {element_count} four-byte floats its persistent id declares"
    )]
    StorageByteLengthMismatch {
        key: String,
        byte_length: usize,
        element_count: usize,
    },
    #[error(
        "the tensor rebuilt by the pickle opcode {opcode:#04x} at offset {offset} has backward hooks"
    )]
    TensorBackwardHooksPresent { opcode: u8, offset: usize },
    #[error(
        "the element count of the tensor rebuilt by the pickle opcode {opcode:#04x} at offset {offset} overflows usize"
    )]
    TensorElementCountOverflow { opcode: u8, offset: usize },
    #[error("a tensor of shape {shape:?} with strides {stride:?} is not stored contiguously")]
    TensorNotContiguous {
        shape: Vec<usize>,
        stride: Vec<usize>,
    },
    #[error(
        "a tensor of shape {shape:?} at element {storage_offset} lies outside the {storage_element_count} elements of its storage {key}"
    )]
    TensorOutsideStorage {
        key: String,
        shape: Vec<usize>,
        storage_offset: usize,
        storage_element_count: usize,
    },
    #[error(
        "the shape of the tensor rebuilt by the pickle opcode {opcode:#04x} at offset {offset} is not a tuple of non-negative integers"
    )]
    TensorShapeNotDimensions { opcode: u8, offset: usize },
    #[error("the storage offset of a tensor does not fit usize")]
    TensorStorageOffsetNotUsize(#[source] TryFromIntError),
    #[error(
        "the strides of the tensor rebuilt by the pickle opcode {opcode:#04x} at offset {offset} are not a tuple of non-negative integers"
    )]
    TensorStrideNotDimensions { opcode: u8, offset: usize },
    #[error("the zip central directory entry {entry_index} is malformed")]
    ZipCentralDirectoryEntryMalformed { entry_index: usize },
    #[error(
        "the archive does not end with a zip end of central directory record without a comment"
    )]
    ZipEndOfCentralDirectoryMissing,
    #[error(
        "the zip entry {name} is compressed with method {compression_method}, but only stored entries are supported"
    )]
    ZipEntryCompressed {
        name: String,
        compression_method: u16,
    },
    #[error("the data of the zip entry {name} extends past the end of the file")]
    ZipEntryDataOutsideFile { name: String },
    #[error("the zip entry {name} appears more than once")]
    ZipEntryDuplicated { name: String },
    #[error("the zip entry {name} is encrypted")]
    ZipEntryEncrypted { name: String },
    #[error("the archive has no zip entry {name}")]
    ZipEntryMissing { name: String },
    #[error("the name of the zip central directory entry {entry_index} is not UTF-8")]
    ZipEntryNameNotUtf8 {
        entry_index: usize,
        #[source]
        source: FromUtf8Error,
    },
    #[error("the local header of the zip entry {name} is malformed or names another entry")]
    ZipLocalHeaderMalformed { name: String },
    #[error("zip64 archives are not supported")]
    Zip64Unsupported,
    #[error("the zip archive spans more than one disk")]
    ZipSpansMultipleDisks,
}
