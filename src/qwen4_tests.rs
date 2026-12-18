use super::*;
use std::{fs, io::Seek, path::PathBuf};

// Pinned independently with Python's struct.pack and hashlib, including
// the padding and the last row of each file.
const FIXTURE: [Artifact; 2] = [
    Artifact {
        name: "first.gguf",
        size: 396,
        sha256: "40f36a02dbfc9921fa8a7c639cd1eadf0aec0d91d10976101ebe45ca6befe880",
    },
    Artifact {
        name: "second.gguf",
        size: 300,
        sha256: "61d396fb0b94b3704fee67a28f117e2892dcca6bf25da110f6993ba87f0fd809",
    },
];

fn string(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

fn part(i: u16, name: &str, total: i32) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend((if i == 0 { 5u64 } else { 3 }).to_le_bytes());
    for (key, n) in [("split.no", i), ("split.count", 2)] {
        string(&mut b, key);
        b.extend(2u32.to_le_bytes());
        b.extend(n.to_le_bytes());
    }
    string(&mut b, "split.tensors.count");
    b.extend(5u32.to_le_bytes());
    b.extend(total.to_le_bytes());
    if i == 0 {
        string(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        string(&mut b, "fixture");
        string(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        string(&mut b, "A");
        string(&mut b, "B");
    }
    string(&mut b, name);
    b.extend(2u32.to_le_bytes());
    b.extend(64u64.to_le_bytes());
    b.extend(3u64.to_le_bytes());
    b.extend((if i == 0 { 2u32 } else { 20 }).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    for n in 1..=6 {
        b.extend(f16::from_f32(n as f32).to_le_bytes());
        b.extend([0xf0 - i as u8; 16]);
    }
    b
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!(
            "medusa-gguf-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir)?;
        let f = Self(dir);
        fs::write(f.0.join(FIXTURE[0].name), part(0, TOKEN_EMBEDDING, 2))?;
        fs::write(f.0.join(FIXTURE[1].name), part(1, EMBEDDING, 2))?;
        Ok(f)
    }
    fn index(&self) -> Result<Index> {
        Index::from_parts(&self.0, &FIXTURE)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for f in FIXTURE {
            let _ = fs::remove_file(self.0.join(f.name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

#[test]
fn verifies_and_gathers_rows_in_any_order() -> Result<()> {
    let f = Fixture::new()?;
    let index = f.index()?;
    assert_eq!(index.architecture(), "fixture");
    let mut w = index.verify()?;
    let mut buf = [0u8; 36];
    w.read_row(TOKEN_EMBEDDING, 1, &mut buf)?;
    let v = decode_row(2, &buf)?;
    assert_eq!([v[0], v[16], v[32], v[48]], [-24., 21., -32., 28.]);
    let pos = w.0.shards[1].file.stream_position()?;
    for row in [2, 0, 1, 2] {
        let v = w.embedding(row)?;
        let s = (row * 2 + 1) as f32;
        assert_eq!(v.len(), 64);
        assert_eq!(
            [v[0], v[16], v[32], v[48]],
            [113. * s, 89. * s, 113. * (s + 1.), 89. * (s + 1.)]
        );
    }
    assert_eq!(pos, w.0.shards[1].file.stream_position()?);
    assert!(w.embedding(3).is_err());
    assert!(w.embedding(usize::MAX).is_err());
    assert!(w.read_row("missing", 0, &mut buf).is_err());
    assert!(w.read_row(EMBEDDING, 0, &mut buf[..35]).is_err());
    fs::write(f.0.join(FIXTURE[1].name), b"truncated")?;
    assert!(w.embedding(0).is_err());
    Ok(())
}

#[test]
fn rejects_missing_inconsistent_and_corrupt_shards() -> Result<()> {
    let f = Fixture::new()?;
    let path = f.0.join(FIXTURE[1].name);
    let mut bad = part(1, EMBEDDING, 2);
    *bad.last_mut().unwrap() ^= 1;
    fs::write(&path, bad)?;
    let err = f.index()?.verify().err().unwrap();
    assert!(format!("{err:#}").contains("SHA-256 mismatch"));
    for (name, total) in [(EMBEDDING, 3), (TOKEN_EMBEDDING, 2)] {
        let mut bytes = part(1, name, total);
        bytes.resize(FIXTURE[1].size, 0);
        fs::write(&path, bytes)?;
        assert!(f.index().is_err());
    }
    fs::remove_file(&path)?;
    assert!(f.index().is_err());
    Ok(())
}

#[test]
fn sparse_table_reads_beyond_four_gib() -> Result<()> {
    let f = Fixture::new()?;
    let mut w = f.index()?.verify()?;
    // Simulate an already verified, large table. Write one 36-byte row in
    // a sparse hole without hashing or allocating gigabytes in this test.
    let row = 120_000_000;
    let t = w.0.tensors.get_mut(EMBEDDING).unwrap();
    t.dims[1] = row + 1;
    t.bytes = (t.row_bytes * (row + 1)) as u64;
    let offset = t.offset + t.bytes - t.row_bytes as u64;
    assert!(offset > u32::MAX as u64);
    let sh = &mut w.0.shards[1];
    let writer = fs::OpenOptions::new()
        .write(true)
        .open(f.0.join(FIXTURE[1].name))?;
    writer.write_all_at(&[0x5a; 36], offset)?;
    sh.stamp = stamp(&sh.file)?;
    let mut buf = [0; 36];
    w.read_row(EMBEDDING, row, &mut buf)?;
    assert_eq!(buf, [0x5a; 36]);
    assert!(w.read_row(EMBEDDING, row + 1, &mut buf).is_err());
    Ok(())
}

#[test]
fn non_linear_codes_and_half_scale_cover_both_nibbles() -> Result<()> {
    // Scale -0.5. The low nibbles walk the table forwards and high backwards.
    let block = [
        0x00, 0xb8, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c,
        0x2d, 0x1e, 0x0f,
    ];
    let expected = [
        63.5, 52., 41.5, 32.5, 24.5, 17.5, 11., 5., -0.5, -6.5, -12.5, -19., -26.5, -34.5, -44.5,
        -56.5,
    ];
    let v = decode_row(20, &block)?;
    assert_eq!(v[..16], expected);
    assert!(v[16..].iter().eq(expected.iter().rev()));
    assert!(decode_row(20, &block[1..]).is_err());
    assert!(decode_row(12, &block).is_err());
    Ok(())
}

#[test]
fn streamed_digest_matches_sha2_across_short_reads_and_chunk_boundaries() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::{self, Read};

    struct Short<'a>(&'a [u8]);
    impl Read for Short<'_> {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            let n = dst.len().min(4093);
            self.0.read(&mut dst[..n])
        }
    }

    let c = VERIFY_CHUNK;
    let mut data: Vec<_> = (0..2 * c + 17).map(|i| (i % 251) as u8).collect();
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    for n in [0, 1, c - 1, c, c + 1, 2 * c, data.len()] {
        let bytes = &data[..n];
        verify_bytes(&mut Short(bytes), n, &digest(bytes))?;
    }

    // Correct prefix digest, wrong physical length in either direction.
    let n = 2 * c;
    let expected = digest(&data[..n]);
    assert!(verify_bytes(&mut &data[..n], n + 1, &expected).is_err());
    assert!(verify_bytes(&mut &data[..=n], n, &expected).is_err());
    let expected = digest(&data);
    for i in [0, c - 1, c, n, data.len() - 1] {
        data[i] ^= 1;
        let err = verify_bytes(&mut &data[..], data.len(), &expected).unwrap_err();
        assert!(
            format!("{err:#}").contains("SHA-256 mismatch"),
            "byte {i}: {err:#}"
        );
        data[i] ^= 1;
    }
    Ok(())
}

#[test]
fn same_size_writes_invalidate_index_and_checked_rows_on_each_shard() -> Result<()> {
    for (i, tensor) in [TOKEN_EMBEDDING, EMBEDDING].into_iter().enumerate() {
        let f = Fixture::new()?;
        let index = f.index()?;
        let weights = f.index()?.verify()?;
        let path = f.0.join(FIXTURE[i].name);
        let file = fs::OpenOptions::new().read(true).write(true).open(path)?;
        let last = FIXTURE[i].size as u64 - 1;
        let mut byte = [0];
        file.read_exact_at(&mut byte, last)?;
        file.write_all_at(&[byte[0] ^ 1], last)?;
        // Avoid depending on clock resolution or timing between writes.
        file.set_modified(std::time::UNIX_EPOCH)?;
        assert_eq!(file.metadata()?.len(), last + 1);

        let before = index.verify().err().expect("changed index accepted");
        let after = weights.read_row(tensor, 2, &mut [0; 36]).unwrap_err();
        for err in [before, after] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains(FIXTURE[i].name) && msg.contains("changed"),
                "{msg}"
            );
        }
        // A fresh index sees the new timestamps. Only the pinned digest can reject it.
        let err = f.index()?.verify().err().expect("corrupt shard accepted");
        let msg = format!("{err:#}");
        assert!(
            msg.contains(FIXTURE[i].name) && msg.contains("SHA-256 mismatch"),
            "{msg}"
        );
    }
    Ok(())
}
