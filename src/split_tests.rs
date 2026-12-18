use super::*;
use std::io::Cursor;

// Disk order: name, dimensions, GGML type, byte offset relative to data.
type Entry<'a> = (&'a str, &'a [u64], u32, u64);
const FIRST: Entry<'static> = ("a", &[64, 4], 20, 0);
const SECOND: Entry<'static> = ("b", &[32, 1], 20, 256);

fn string(buf: &mut Vec<u8>, value: &str) {
    buf.extend((value.len() as u64).to_le_bytes());
    buf.extend(value.as_bytes());
}

// The second shard deliberately has no general.architecture.
fn shard(no: u16, count: u16, total: i32, entries: [Entry<'_>; 2]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    let metadata = [
        ("split.no", 2u32, no.to_le_bytes().to_vec()),
        ("split.count", 2, count.to_le_bytes().to_vec()),
        ("split.tensors.count", 5, total.to_le_bytes().to_vec()),
        ("general.alignment", 4, 128u32.to_le_bytes().to_vec()),
    ];
    bytes.extend((metadata.len() as u64).to_le_bytes());
    for (key, kind, value) in metadata {
        string(&mut bytes, key);
        bytes.extend(kind.to_le_bytes());
        bytes.extend(value);
    }
    for (name, dims, kind, offset) in entries {
        string(&mut bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for n in dims {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(640, 0);
    bytes
}

fn read_shard(bytes: &[u8]) -> anyhow::Result<Header> {
    parse(Cursor::new(bytes), bytes.len() as u64, 1, 2)
}

#[test]
fn second_shard_iq4_nl_uses_disk_rows_and_custom_alignment() -> anyhow::Result<()> {
    let bytes = shard(1, 2, 3, [FIRST, SECOND]);
    let header = read_shard(&bytes)?;
    assert_eq!(header.total, 3);
    assert_eq!(header.tensors.len(), 2);
    let (name, info) = &header.tensors[0];
    assert_eq!(name, "a");
    assert_eq!(info.dims, [64, 4]);
    assert_eq!(info.kind, 20);
    // Two 32-element IQ4_NL blocks per row, each 16 packed bytes plus an f16 scale.
    assert_eq!((info.row_bytes, info.bytes, info.offset), (36, 144, 256));
    let (_, last) = &header.tensors[1];
    assert_eq!((last.bytes, last.offset), (18, 512));
    Ok(())
}

#[test]
fn rejects_wrong_split_identity_or_impossible_totals() {
    for (no, count, total) in [
        (0, 2, 3),
        (2, 2, 3),
        (1, 3, 3),
        (1, 2, 1),
        (1, 2, 0),
        (1, 2, -1),
    ] {
        let bytes = shard(no, count, total, [FIRST, SECOND]);
        assert!(read_shard(&bytes).is_err(), "{no}/{count}, total {total}");
    }
}

#[test]
fn rejects_invalid_tensor_layouts() {
    let invalid: &[Entry<'_>] = &[
        ("a", &[32, 1], 20, 256), // duplicate name
        ("b", &[32, 1], 20, 128), // overlaps the first tensor by 16 bytes
        ("b", &[32, 1], 20, 224), // aligned to 32 but not 128
        ("b", &[48, 2], 20, 256), // total divisible by 32, individual rows are not
        ("b", &[], 20, 256),
        ("b", &[32, 0], 20, 256),
        ("b", &[32, 1], u32::MAX, 256),
        ("b", &[64, (1 << 62) + 1], 20, 256), // byte count overflow
        ("b", &[32, 1], 20, u64::MAX - 127),  // absolute offset overflow
    ];
    for &bad in invalid {
        let bytes = shard(1, 2, 3, [FIRST, bad]);
        assert!(read_shard(&bytes).is_err(), "{bad:?}");
    }
}

#[test]
fn rejects_truncated_or_invalid_headers_and_missing_tensor_bytes() {
    let bytes = shard(1, 2, 3, [FIRST, SECOND]);
    // Short reads in the prologue, metadata and tensor table, then one missing data byte.
    for end in [0, 23, 71, 192, 529] {
        assert!(read_shard(&bytes[..end]).is_err(), "length {end}");
    }
    for index in [0, 4] {
        let mut bad = bytes.clone();
        bad[index] = 0;
        assert!(read_shard(&bad).is_err(), "byte {index}");
    }
}
