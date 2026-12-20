#![no_main]

use libfuzzer_sys::fuzz_target;
use tinyllm::gguf::parse_header;

fuzz_target!(|data: &[u8]| {
    if let Ok(header) = parse_header(data) {
        for t in &header.tensors {
            let _ = t.n_elements();
            let _ = t.ggml_type();
            let _ = t.byte_size();
        }
        let _ = header.metadata.len();
    }
});
