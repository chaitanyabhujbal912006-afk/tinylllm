//! Error type shared by every module.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// Underlying I/O failure (open, mmap, socket).
    Io(String),
    /// The file or input is malformed (bad magic, truncated, out-of-range).
    Format(String),
    /// Well-formed but not supported by this engine (e.g. an unsupported quantization).
    Unsupported(String),
    /// Caller passed an invalid argument (context overflow, bad token id, ...).
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(m) => write!(f, "I/O error: {m}"),
            Error::Format(m) => write!(f, "format error: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Invalid(m) => write!(f, "invalid: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}
