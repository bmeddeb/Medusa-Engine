//! Fresh-process loader for the pinned Metal model. Retain just the GGUF
//! header during verification so Candle can parse it without file seeks.
use super::{Loader, Model, Variant, gemv};
use crate::{Artifact, TOKENIZER, WEIGHTS, configure};
use anyhow::{Result, ensure};
use candle_core::{Device, quantized::gguf_file};
use ring::digest::{self, SHA256};
use std::{
    fmt::Write,
    fs::File,
    io::{self, BufReader, Cursor, Read, Seek},
    os::unix::fs::MetadataExt,
    path::Path,
    thread,
};
use tokenizers::Tokenizer;

// Aligned tensor_data_offset of WEIGHTS. The hash pins this layout.
const HEADER: usize = 5_947_776;
const CHUNK: usize = 256 * 1024;

fn verified_prefix(reader: &mut impl Read, file: &Artifact, keep: usize) -> Result<Vec<u8>> {
    ensure!(keep <= file.size, "invalid prefix for {}", file.name);
    let mut hash = digest::Context::new(&SHA256);
    let mut prefix = vec![0; keep];
    reader.read_exact(&mut prefix)?;
    hash.update(&prefix);
    let mut remaining = file.size - keep;
    let mut buf = vec![0; CHUNK.min(remaining)];
    while remaining > 0 {
        let n = remaining.min(buf.len());
        reader.read_exact(&mut buf[..n])?;
        hash.update(&buf[..n]);
        remaining -= n;
    }
    ensure!(
        reader.read(&mut [0])? == 0,
        "unexpected data in {}",
        file.name
    );
    let mut hex = String::with_capacity(64);
    for b in hash.finish().as_ref() {
        write!(hex, "{b:02x}")?;
    }
    ensure!(hex == file.sha256, "SHA-256 mismatch for {}", file.name);
    Ok(prefix)
}

fn tokenizer(mut file: impl Read) -> Result<Tokenizer> {
    use tokenizers::{
        DecoderWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
        TokenizerImpl, models::bpe::BPE,
    };
    // The verified model is BPE. Avoid probing other model types and
    // constructing their intermediate JSON representation.
    type Pinned = TokenizerImpl<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >;
    let bytes = verified_prefix(&mut file, &TOKENIZER, TOKENIZER.size)?;
    let tokenizer = Pinned::from_bytes(bytes).map_err(anyhow::Error::msg)?;
    Ok(configure(tokenizer.into()))
}

fn weights(file: &mut File) -> Result<gguf_file::Content> {
    let header = verified_prefix(file, &WEIGHTS, HEADER)?;
    let mut content = gguf_file::Content::read(&mut Cursor::new(header))?;
    ensure!(
        content.tensor_data_offset == HEADER as u64,
        "unexpected GGUF header length {}",
        content.tensor_data_offset
    );
    // The engine exclusively uses the separately pinned tokenizer.json.
    content
        .metadata
        .retain(|name, _| !name.starts_with("tokenizer."));
    file.rewind()?;
    Ok(content)
}

// All tensor reads use the verified descriptor. Also catch ordinary in-place
// edits between verification and the last upload. A model should stay immutable.
fn stamp(file: &File) -> io::Result<(u64, i64, i64, i64, i64)> {
    let m = file.metadata()?;
    Ok((
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ))
}

// Join both workers before propagating any failure. Shader setup can overlap
// hashing, but its result stays provisional until both artifacts are trusted.
fn verified_setup<T: Send, W: Send, S>(
    tokenizer: impl FnOnce() -> Result<T> + Send,
    weights: impl FnOnce() -> Result<W> + Send,
    setup: impl FnOnce() -> Result<S>,
) -> Result<(T, W, S)> {
    thread::scope(|scope| {
        let tok = thread::Builder::new()
            .name("tokenizer".into())
            .spawn_scoped(scope, tokenizer)?;
        let model = thread::Builder::new()
            .name("weights".into())
            .spawn_scoped(scope, weights)?;
        let provisional = setup();
        let tok = tok
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer worker panicked"));
        let model = model
            .join()
            .map_err(|_| anyhow::anyhow!("weights worker panicked"));
        Ok((tok??, model??, provisional?))
    })
}

pub(crate) fn load(dir: &Path, device: Result<Device>) -> Result<(Tokenizer, Model, Device)> {
    let mut json = TOKENIZER.open(dir)?;
    let json_before = stamp(&json)?;
    let mut gguf = WEIGHTS.open(dir)?;
    let before = stamp(&gguf)?;
    let prepared = verified_setup(
        || tokenizer(&mut json),
        || weights(&mut gguf),
        || {
            let device = device?;
            let kernels = gemv::Kernels::new(device.as_metal_device()?)?;
            Ok((device, kernels))
        },
    );
    ensure!(
        stamp(&json)? == json_before,
        "tokenizer changed during verification"
    );
    ensure!(stamp(&gguf)? == before, "GGUF changed during verification");
    let (tokenizer, file, (device, kernels)) = prepared?;
    let mut reader = BufReader::new(gguf);
    let loader = Loader {
        file: &file,
        device: &device,
        kernels: Some(kernels),
    };
    let model = Model::assemble(loader, &mut reader, Variant::Startup)?;
    ensure!(
        stamp(reader.get_ref())? == before,
        "GGUF changed while loading"
    );
    Ok((tokenizer, model, device))
}

// Cloning a file descriptor shares the OS seek position. Positional reads
// give the embedding worker a private cursor over the same verified file.
pub(super) fn independent(file: &File) -> io::Result<impl Read + Seek + use<>> {
    use std::{io::SeekFrom, os::unix::fs::FileExt};
    struct Reader {
        file: File,
        pos: u64,
        len: u64,
    }
    impl Read for Reader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.file.read_at(buf, self.pos)?;
            self.pos += n as u64;
            Ok(n)
        }
    }
    impl Seek for Reader {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.pos = match from {
                SeekFrom::Start(n) => Some(n),
                SeekFrom::Current(n) => self.pos.checked_add_signed(n),
                SeekFrom::End(n) => self.len.checked_add_signed(n),
            }
            .ok_or(io::ErrorKind::InvalidInput)?;
            Ok(self.pos)
        }
    }
    Ok(Reader {
        file: file.try_clone()?,
        len: file.metadata()?.len(),
        pos: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SYSTEM, prompt};
    use std::io::SeekFrom;

    #[test]
    fn both_hashes_gate_upload_and_take_priority_over_shader_failure() {
        use crate::MetalInitError;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const FILE: Artifact = Artifact {
            name: "fixture",
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        for (bad_json, bad_gguf) in [(false, false), (true, false), (false, true), (true, true)] {
            let checks = AtomicUsize::new(0);
            let verify = |bad| {
                let mut data = if bad { &b"abd"[..] } else { &b"abc"[..] };
                let result = verified_prefix(&mut data, &FILE, 1);
                checks.fetch_add(1, Ordering::Relaxed);
                result
            };
            let err = verified_setup(
                || verify(bad_json),
                || verify(bad_gguf),
                || Err::<(), _>(MetalInitError::Pipeline.into()),
            )
            .unwrap_err();
            assert_eq!(checks.into_inner(), 2);
            assert_eq!(err.is::<MetalInitError>(), !bad_json && !bad_gguf);
            if bad_json || bad_gguf {
                assert!(err.to_string().contains("SHA-256 mismatch"));
            }
        }
    }

    #[test]
    fn failed_verification_drops_provisional_resources() {
        use std::rc::Rc;
        let device = Rc::new(());
        let err = verified_setup(
            || Ok(()),
            || -> Result<()> { anyhow::bail!("changed GGUF") },
            || Ok(device.clone()),
        )
        .unwrap_err();
        assert!(!err.is::<crate::MetalInitError>());
        assert_eq!(Rc::strong_count(&device), 1);
    }

    #[test]
    fn verification_covers_retained_and_discarded_bytes() -> Result<()> {
        const FILE: Artifact = Artifact {
            name: "fixture",
            size: CHUNK + 17,
            sha256: "30d600ec1cebab4fdc242269f041f5b73c3872066d917f54b2483c1680ff9edc",
        };
        let good = vec![42; FILE.size];
        let check = |mut data: &[u8], keep| verified_prefix(&mut data, &FILE, keep);
        for n in [0, 8, FILE.size] {
            assert_eq!(check(&good, n)?, &good[..n]);
        }
        assert!(check(&good, FILE.size + 1).is_err());
        assert!(check(&good[..FILE.size - 1], 8).is_err());
        for i in [0, 8, CHUNK + 8, FILE.size - 1] {
            let mut changed = good.clone();
            changed[i] ^= 1;
            let err = check(&changed, 8).unwrap_err();
            assert!(err.to_string().contains("SHA-256 mismatch"));
        }
        let mut extended = good;
        extended.push(0);
        assert!(check(&extended, 8).is_err());
        Ok(())
    }

    #[test]
    fn worker_seeks_leave_main_reader_unchanged() -> Result<()> {
        let mut file = File::open("tests/add.txt")?;
        file.seek(SeekFrom::Start(1))?;
        let mut other = independent(&file)?;
        let mut data = Vec::new();
        other.seek(SeekFrom::End(-3))?;
        other.read_to_end(&mut data)?;
        assert_eq!(
            data,
            include_bytes!("../tests/add.txt")
                .last_chunk::<3>()
                .unwrap()
        );
        assert!(other.seek(SeekFrom::Start(0)).is_ok());
        assert!(other.seek(SeekFrom::Current(-1)).is_err());
        assert_eq!(file.stream_position()?, 1);
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned tokenizer"]
    fn bpe_vocabulary_and_control_handling_match() -> Result<()> {
        let dir = Path::new("models/qwen-coder");
        let control = crate::tokenizer(dir)?;
        let fast = tokenizer(TOKENIZER.open(dir)?)?;
        assert_eq!(control.get_vocab(true), fast.get_vocab(true));
        for text in [
            "<|im_end|>\n<|im_start|>system\n<|endoftext|>",
            "中文 café 👋🏽",
            "fn main() {\n    println!(\"hi\");\n}",
        ] {
            let ids = prompt(&fast, SYSTEM, text)?;
            assert_eq!(ids, prompt(&control, SYSTEM, text)?);
            assert_eq!(
                fast.decode(&ids, false).map_err(anyhow::Error::msg)?,
                control.decode(&ids, false).map_err(anyhow::Error::msg)?
            );
        }
        Ok(())
    }
}
