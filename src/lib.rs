//! tinyllm: a from-scratch LLM inference engine.
//!
//! Pipeline: [`gguf`] (mmap'd model file) -> [`model`] (forward pass using [`ops`] and the
//! quantized kernels in [`quant`]) -> [`sampler`] -> [`tokenizer`] decode. [`generate`]
//! ties them together and [`server`] exposes an OpenAI-compatible HTTP API.

pub mod chat;
pub mod error;
pub mod generate;
pub mod gguf;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod server;
pub mod tokenizer;

pub use error::{Error, Result};
