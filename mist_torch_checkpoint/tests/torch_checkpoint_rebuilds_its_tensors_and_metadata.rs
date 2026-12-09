use mist_torch_checkpoint::pickle_dict_entry::PickleDictEntry;
use mist_torch_checkpoint::pickle_value::PickleValue;
use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_tensor::TorchTensor;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

fn entry(key: &str, value: PickleValue) -> PickleDictEntry<PickleValue> {
    PickleDictEntry {
        key: PickleValue::String(key.to_owned()),
        value,
    }
}

fn checkpoint_pickle_bytes() -> Vec<u8> {
    PickleBytes::default()
        .opcode(0x80)
        .raw(&[2])
        .opcode(b'}')
        .opcode(b'q')
        .raw(&[0])
        .opcode(b'(')
        .bin_unicode("head")
        .global("collections", "OrderedDict")
        .opcode(b'q')
        .raw(&[1])
        .opcode(b')')
        .opcode(b'R')
        .opcode(b'(')
        .bin_unicode("q.weight")
        .global("torch._utils", "_rebuild_tensor_v2")
        .opcode(b'(')
        .opcode(b'(')
        .bin_unicode("storage")
        .global("torch", "FloatStorage")
        .bin_unicode("0")
        .bin_unicode("cpu")
        .bin_int1(6)
        .opcode(b't')
        .opcode(b'Q')
        .bin_int1(0)
        .bin_int1(2)
        .bin_int1(3)
        .opcode(0x86)
        .bin_int1(3)
        .bin_int1(1)
        .opcode(0x86)
        .opcode(0x89)
        .opcode(b'h')
        .raw(&[1])
        .opcode(b')')
        .opcode(b'R')
        .opcode(b't')
        .opcode(b'R')
        .opcode(b'u')
        .opcode(b'}')
        .bin_unicode("_metadata")
        .opcode(b'h')
        .raw(&[1])
        .opcode(b')')
        .opcode(b'R')
        .opcode(b's')
        .opcode(b'b')
        .bin_unicode("temperature")
        .bin_float(2.5)
        .bin_unicode("lora")
        .bin_int2(300)
        .bin_unicode("samples")
        .bin_int(262_144)
        .bin_unicode("flags")
        .opcode(b']')
        .opcode(b'(')
        .opcode(0x88)
        .opcode(0x89)
        .opcode(b'e')
        .bin_unicode("bias_shape")
        .bin_int1(7)
        .opcode(0x85)
        .bin_unicode("init_source")
        .opcode(b'N')
        .bin_unicode("holdout")
        .opcode(b']')
        .bin_unicode("mmlu")
        .opcode(b'a')
        .opcode(b'u')
        .opcode(b'.')
        .bytes
        .unwrap()
}

fn expected_checkpoint() -> TorchCheckpoint {
    TorchCheckpoint {
        root: PickleValue::Dict(vec![
            entry(
                "head",
                PickleValue::OrderedDictWithState {
                    entries: vec![entry(
                        "q.weight",
                        PickleValue::Tensor(TorchTensor {
                            shape: vec![2, 3],
                            values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                        }),
                    )],
                    state: vec![entry("_metadata", PickleValue::OrderedDict(Vec::new()))],
                },
            ),
            entry("temperature", PickleValue::Float(2.5)),
            entry("lora", PickleValue::Int(300)),
            entry("samples", PickleValue::Int(262_144)),
            entry(
                "flags",
                PickleValue::List(vec![PickleValue::Bool(true), PickleValue::Bool(false)]),
            ),
            entry("bias_shape", PickleValue::Tuple(vec![PickleValue::Int(7)])),
            entry("init_source", PickleValue::None),
            entry(
                "holdout",
                PickleValue::List(vec![PickleValue::String("mmlu".to_owned())]),
            ),
        ]),
    }
}

#[test]
fn torch_checkpoint_rebuilds_its_tensors_and_metadata() {
    let archive = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
        checkpoint_pickle_bytes(),
        vec![UncompressedZipEntry::named(
            "head/data/0",
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]
                .map(f32::to_le_bytes)
                .concat(),
        )],
    ))
    .unwrap();

    assert_eq!(
        TorchCheckpoint::read(&archive.path, "head").unwrap(),
        expected_checkpoint()
    );
}
