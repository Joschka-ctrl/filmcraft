//! Looking at the footage: SigLIP image and text embeddings on the CPU (native builds only),
//! the tags they give and the moments those make. The weights are downloaded on first use.

pub mod store;
pub mod tags;

#[cfg(not(target_arch = "wasm32"))]
pub mod download;
#[cfg(not(target_arch = "wasm32"))]
pub mod model;
