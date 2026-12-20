#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use tinyllm::server::parse_http_request;

fuzz_target!(|data: &[u8]| {
    let max_body = 64 * 1024;
    let mut cursor = Cursor::new(data);
    if let Ok(req) = parse_http_request(&mut cursor, max_body) {
        assert!(req.body.len() <= max_body);
        let _ = req.header("content-type");
        let _ = req.header("authorization");
    }
});
