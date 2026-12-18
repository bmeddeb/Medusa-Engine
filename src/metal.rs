//! Metal discovery is independent of the model and never selects a fallback.
use crate::Device;
use anyhow::Result;
use std::fmt;

/// Only these device and shader setup failures are marked on load errors.
/// Use `anyhow::Error::downcast_ref` on the initialization result. Resource
/// allocation, file verification and inference errors do not get this marker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MetalInitError {
    NotCompiled,
    UnsupportedOs,
    Unavailable,
    UnsupportedDevice,
    Pipeline,
}

impl fmt::Display for MetalInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotCompiled => "Metal support is disabled in this build",
            Self::UnsupportedOs => "Metal requires macOS 15 or later on Apple silicon",
            Self::Unavailable => "no Metal device is available",
            Self::UnsupportedDevice => "Metal device does not meet the model's kernel requirements",
            Self::Pipeline => "Metal shader setup failed",
        })
    }
}

impl std::error::Error for MetalInitError {}

/// Construct a checked Metal device without reading model files or compiling
/// model shaders. Use [`crate::Engine::load_metal`] for a verified model load.
pub fn metal_device() -> Result<Device> {
    #[cfg(not(feature = "metal"))]
    return Err(MetalInitError::NotCompiled.into());

    #[cfg(all(
        feature = "metal",
        not(all(target_os = "macos", target_arch = "aarch64"))
    ))]
    return Err(MetalInitError::UnsupportedOs.into());

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    {
        use candle_metal_kernels::metal::Device as Gpu;
        use objc2_metal::{MTLDevice, MTLGPUFamily};

        // Candle 0.11.1 unconditionally creates MTLResidencySetDescriptor.
        checked_device(
            objc2::available!(macos = 15.0),
            Gpu::all,
            |gpu| {
                let raw = gpu.as_ref();
                // The largest direct upload is the packed Q8_0 vocabulary.
                const VOCAB_BYTES: usize = crate::VOCAB as usize * (896 / 32) * 34;
                !raw.isRemovable()
                    && raw.hasUnifiedMemory()
                    && raw.supportsFamily(MTLGPUFamily::Apple7)
                    && raw.maxThreadsPerThreadgroup().width >= 512
                    && raw.maxBufferLength() >= VOCAB_BYTES
            },
            |index, gpu| {
                // Candle accepts only an ordinal and enumerates again with
                // swap_remove. Keep the integrated device alive, contain an
                // unexpected constructor unwind and reject any identity change.
                // Neither an unwind nor a queue/buffer error is a retry signal.
                let device = std::panic::catch_unwind(|| Device::new_metal(index))
                    .map_err(|_| anyhow::anyhow!("Candle Metal device construction panicked"))??;
                if device.as_metal_device()?.device().registry_id() != gpu.registry_id() {
                    return Err(MetalInitError::Unavailable.into());
                }
                Ok(device)
            },
        )
    }
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos", target_arch = "aarch64")
))]
fn checked_device<G>(
    supported_os: bool,
    enumerate: impl FnOnce() -> Vec<G>,
    supported: impl Fn(&G) -> bool,
    create: impl FnOnce(usize, &G) -> Result<Device>,
) -> Result<Device> {
    if !supported_os {
        return Err(MetalInitError::UnsupportedOs.into());
    }
    let devices = enumerate();
    if devices.is_empty() {
        return Err(MetalInitError::Unavailable.into());
    }
    let (index, gpu) = devices
        .iter()
        .enumerate()
        .find(|(_, gpu)| supported(gpu))
        .ok_or(MetalInitError::UnsupportedDevice)?;
    create(index, gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "metal"))]
    #[test]
    fn portable_build_is_explicit() {
        assert_eq!(
            metal_device().unwrap_err().downcast_ref(),
            Some(&MetalInitError::NotCompiled)
        );
    }

    #[test]
    fn reject_before_calling_unavailable_apis_or_indexing() {
        for (os, present, expected) in [
            (false, true, MetalInitError::UnsupportedOs),
            (true, false, MetalInitError::Unavailable),
            (true, true, MetalInitError::UnsupportedDevice),
        ] {
            let err = checked_device(
                os,
                || {
                    assert!(os);
                    vec![(); usize::from(present)]
                },
                |_| {
                    assert!(present);
                    false
                },
                |_, _| panic!("must not construct a device"),
            )
            .unwrap_err();
            assert_eq!(err.downcast_ref(), Some(&expected));
        }
    }

    #[test]
    fn constructor_resource_failure_keeps_its_type() {
        use std::io::{Error, ErrorKind};
        let err = checked_device(
            true,
            || vec![false, true],
            |&supported| supported,
            |index, _| {
                assert_eq!(index, 1);
                Err(Error::from(ErrorKind::OutOfMemory).into())
            },
        )
        .unwrap_err();
        assert!(!err.is::<MetalInitError>());
        assert_eq!(
            err.downcast_ref::<Error>().unwrap().kind(),
            ErrorKind::OutOfMemory
        );
    }
}
