//! tinyllm: a from-scratch LLM inference engine.
//!
//! Pipeline: [`gguf`] (mmap'd model file) -> [`model`] (forward pass using [`ops`] and the
//! quantized kernels in [`quant`]) -> [`sampler`] -> [`tokenizer`] decode. [`generate`]
//! ties them together and [`server`] exposes an OpenAI-compatible HTTP API.

#[forbid(unsafe_code)]
pub mod chat;
#[forbid(unsafe_code)]
pub mod error;
#[forbid(unsafe_code)]
pub mod generate;
pub mod gguf;
#[cfg(feature = "mcp")]
#[forbid(unsafe_code)]
pub mod mcp;
#[forbid(unsafe_code)]
pub mod model;
#[forbid(unsafe_code)]
pub mod ops;
pub mod quant;
#[forbid(unsafe_code)]
pub mod sampler;
#[forbid(unsafe_code)]
pub mod server;
#[forbid(unsafe_code)]
pub mod tokenizer;

pub use error::{Error, Result};
