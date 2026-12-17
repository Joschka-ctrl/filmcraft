//! The SigLIP weights and tokenizer, downloaded on first use into the media cache (never into a
//! repository). Each file streams into `<name>.part`, its size and SHA-256 are checked, then it is
//! renamed into place; a wrong checksum deletes the part file and fails. Pure Rust TLS (rustls +
//! RustCrypto) with the operating system's certificate verifier, as the neural voice download.
//!
//! Provenance: https://huggingface.co/google/siglip-base-patch16-224 at revision
//! 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed, licence Apache-2.0 (Zhai et al., "Sigmoid Loss for
//! Language Image Pre-Training"). The model configuration is built into candle-transformers
//! (`siglip::Config::base_patch16_224`), so `config.json` is not needed.

use std::io::{Read, Write};
use std::path::Path;

use sha2::Digest;

/// Folder of the model under the media cache's `Models` folder.
pub const FOLDER: &str = "siglip-base-patch16-224";

/// One file of the package.
#[derive(Debug, Clone, Copy)]
pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";

pub const FILES: &[ModelFile] = &[
    ModelFile {
        name: WEIGHTS,
        url: "https://huggingface.co/google/siglip-base-patch16-224/resolve/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/model.safetensors",
        sha256: "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
        size: 812_672_320,
    },
    ModelFile {
        name: TOKENIZER,
        url: "https://huggingface.co/google/siglip-base-patch16-224/resolve/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/tokenizer.json",
        sha256: "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920",
        size: 2_399_357,
    },
];

/// Progress: `(bytes done, bytes total, file)`; return false to cancel.
pub type Progress<'a> = &'a mut dyn FnMut(u64, u64, &str) -> bool;

/// Why a download stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadError {
    Cancelled,
    Failed(String),
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::Cancelled => f.write_str("stopped"),
            DownloadError::Failed(s) => f.write_str(s),
        }
    }
}

impl From<std::io::Error> for DownloadError {
    fn from(e: std::io::Error) -> Self {
        DownloadError::Failed(e.to_string())
    }
}

/// Whether every file is in `dir` with the right size (the checksum was verified when it was downloaded).
pub fn installed(dir: &Path) -> bool {
    FILES.iter().all(|f| std::fs::metadata(dir.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size))
}

/// Total bytes of the package.
pub fn total_bytes() -> u64 {
    FILES.iter().map(|f| f.size).sum()
}

/// Download the missing files into `dir`.
pub fn download(dir: &Path, progress: Progress) -> Result<(), DownloadError> {
    std::fs::create_dir_all(dir)?;
    let missing: Vec<&ModelFile> = FILES.iter().filter(|f| !std::fs::metadata(dir.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size)).collect();
    let total: u64 = missing.iter().map(|f| f.size).sum();
    let agent = agent();
    let mut done = 0u64;
    for f in missing {
        let part = dir.join(format!("{}.part", f.name));
        let resp = agent.get(f.url).call().map_err(|e| DownloadError::Failed(format!("{}: {e}", f.url)))?;
        let mut body = resp.into_body();
        let mut reader = body.as_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = sha2::Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| DownloadError::Failed(format!("{}: {e}", f.name)))?;
            if n == 0 {
                break;
            }
            let chunk = buf.get(..n).unwrap_or_default();
            hasher.update(chunk);
            out.write_all(chunk)?;
            got += n as u64;
            if got > f.size || !progress(done + got, total, f.name) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(if got > f.size { DownloadError::Failed(format!("{}: larger than expected", f.name)) } else { DownloadError::Cancelled });
            }
        }
        out.flush()?;
        drop(out);
        let sha: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if sha != f.sha256 || got != f.size {
            let _ = std::fs::remove_file(&part);
            return Err(DownloadError::Failed(format!("{}: checksum mismatch (got {sha}, {got} bytes)", f.name)));
        }
        std::fs::rename(&part, dir.join(f.name))?;
        done += f.size;
    }
    Ok(())
}

fn agent() -> ureq::Agent {
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        // a stalled connection ends the download instead of hanging it
        .timeout_per_read(Some(std::time::Duration::from_secs(60)))
        .build()
        .into()
}
