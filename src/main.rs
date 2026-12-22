#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::net::TcpListener;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use tinyllm::chat::{ChatMessage, ChatTemplate};
use tinyllm::error::{Error, Result};
use tinyllm::generate::{generate, generate_with_draft, run as greedy_run, run_with_stops, GenOptions};
use tinyllm::model::{Model, Session};
use tinyllm::sampler::{argmax, Sampler, SamplerParams};
use tinyllm::server::{serve, AppState, ServerOptions, StopFilter};
use tinyllm::tokenizer::Tokenizer;
use tinyllm::{gguf, quant};

const USAGE: &str = "\
tinyllm - a from-scratch LLM inference engine

USAGE:
  tinyllm info <model.gguf> [--tensors]
  tinyllm gen <model.gguf> -p <prompt> [-n 64] [--temp 0.8] [--top-k 40] [--top-p 0.95]
                           [--repeat-penalty 1.0] [--seed N] [--ctx N] [--threads N]
                           [--kv-f16] [--repack] [--speculative] [--speculative-draft N]
                           [--draft-model <draft.gguf>] [--no-bos] [--no-special] [--stats]
  tinyllm chat <model.gguf> [--system TEXT] [-n 256] [--temp 0.8] [--top-k 40] [--top-p 0.95]
                            [--repeat-penalty 1.0] [--seed N] [--ctx N] [--threads N] [--kv-f16]
                            [--repack]
  tinyllm tokenize <model.gguf> -p <text> [--no-bos] [--no-special]
  tinyllm logits <model.gguf> (--ids 1,2,3 | -p <text>) [--all] [--ctx N]
  tinyllm greedy <model.gguf> (--ids 1,2,3 | -p <text>) [-n 64] [--ctx N] [--threads N]
  tinyllm bench <model.gguf> [--pp 64] [--tg 64] [--reps 3] [--threads N] [--kv-f16] [--repack] [--json]
  tinyllm serve <model.gguf> [--addr 127.0.0.1:8080] [--api-key KEY] [--ctx N]
                             [--max-tokens N] [--model-name NAME] [--threads N] [--kv-f16] [--repack]
  tinyllm mcp <model.gguf> [--http ADDR] [--token TOKEN] [--ctx N] [--max-tokens N]
                           [--timeout-ms N] [--threads N] [--kv-f16] [--repack]  (requires --features mcp)

The server reads TINYLLM_API_KEY if --api-key is not given; mcp reads TINYLLM_MCP_TOKEN or TINYLLM_API_KEY.";

/// Flags that take a value. Everything else starting with `-` is a boolean switch.
const VALUE_FLAGS: &[&str] = &[
    "-p",
    "--prompt",
    "--system",
    "-n",
    "--temp",
    "--top-k",
    "--top-p",
    "--repeat-penalty",
    "--seed",
    "--ctx",
    "--threads",
    "--speculative-draft",
    "--draft-model",
    "--ids",
    "--pp",
    "--tg",
    "--reps",
    "--addr",
    "--api-key",
    "--max-tokens",
    "--model-name",
    "--http",
    "--token",
    "--timeout-ms",
];

struct Args {
    pos: Vec<String>,
    vals: HashMap<String, String>,
    switches: Vec<String>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Args> {
        let (mut pos, mut vals, mut switches) = (vec![], HashMap::new(), vec![]);
        let mut it = raw.iter();
        while let Some(a) = it.next() {
            if VALUE_FLAGS.contains(&a.as_str()) {
                let v = it.next().ok_or_else(|| Error::Invalid(format!("{a} needs a value")))?;
                vals.insert(a.clone(), v.clone());
            } else if a.starts_with('-') && a.len() > 1 {
                switches.push(a.clone());
            } else {
                pos.push(a.clone());
            }
        }
        Ok(Args { pos, vals, switches })
    }
    fn has(&self, s: &str) -> bool {
        self.switches.iter().any(|x| x == s)
    }
    fn get(&self, names: &[&str]) -> Option<&String> {
        names.iter().find_map(|n| self.vals.get(*n))
    }
    fn num<T: std::str::FromStr>(&self, names: &[&str], default: T) -> Result<T> {
        match self.get(names) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| Error::Invalid(format!("invalid value '{v}' for {}", names[0]))),
        }
    }
    fn model_path(&self) -> Result<&str> {
        self.pos.get(1).map(String::as_str).ok_or_else(|| Error::Invalid("missing <model.gguf>".into()))
    }
}

fn init_threads(args: &Args) -> Result<()> {
    if let Some(n) = args.get(&["--threads"]) {
        let n: usize = n.parse().map_err(|_| Error::Invalid("invalid --threads".into()))?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build_global()
            .map_err(|e| Error::Invalid(e.to_string()))?;
    }
    Ok(())
}

fn load(args: &Args) -> Result<(Model, Tokenizer)> {
    let path = args.model_path()?;
    let model = Model::open_with_options(path, args.has("--repack"))?;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    if tok.vocab_size() != model.cfg.vocab_size {
        return Err(Error::Format("tokenizer and model vocabulary sizes differ".into()));
    }
    Ok((model, tok))
}

fn cmd_info(args: &Args) -> Result<()> {
    let g = gguf::GgufFile::open(args.model_path()?)?;
    println!(
        "GGUF v{}  ({} metadata keys, {} tensors)",
        g.header.version,
        g.header.metadata.len(),
        g.header.tensors.len()
    );
    let mut keys: Vec<_> = g.header.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let v = &g.header.metadata[k];
        let shown = match v {
            gguf::MetaValue::Array(a) => format!("[array of {}]", a.len()),
            gguf::MetaValue::Str(s) if s.len() > 80 => {
                format!("\"{}...\"", &s[..s.char_indices().nth(77).map_or(s.len(), |(i, _)| i)])
            }
            other => format!("{other:?}"),
        };
        println!("  {k} = {shown}");
    }
    let mut by_type: HashMap<&str, (usize, u64)> = HashMap::new();
    for t in &g.header.tensors {
        let e = by_type.entry(gguf::type_name(t.ty_id)).or_default();
        e.0 += 1;
        e.1 += t.byte_size().unwrap_or(0);
    }
    let mut types: Vec<_> = by_type.into_iter().collect();
    types.sort();
    for (n, (c, b)) in types {
        println!("  tensors {n}: {c} ({:.1} MiB)", b as f64 / 1048576.0);
    }
    if args.has("--tensors") {
        for t in &g.header.tensors {
            println!("  {:<40} {:<5} {:?}", t.name, gguf::type_name(t.ty_id), t.dims);
        }
    }
    println!("kernels: {}", quant::kernel_name());
    Ok(())
}

fn cmd_gen(args: &Args) -> Result<()> {
    init_threads(args)?;
    let (model, tok) = load(args)?;
    let prompt = args.get(&["-p", "--prompt"]).ok_or_else(|| Error::Invalid("missing -p <prompt>".into()))?;
    let n_ctx: usize = args.num(&["--ctx"], 2048)?;
    let mut session = Session::new_with_kv_f16(&model, n_ctx, args.has("--kv-f16"))?;
    let mut sampler = Sampler::new(SamplerParams {
        temperature: args.num(&["--temp"], 0.8)?,
        top_k: args.num(&["--top-k"], 40)?,
        top_p: args.num(&["--top-p"], 0.95)?,
        repeat_penalty: args.num(&["--repeat-penalty"], 1.0)?,
        repeat_last_n: 64,
        seed: args.num(&["--seed"], 0x5eed)?,
    });
    let draft_path = args.get(&["--draft-model"]);
    let default_draft = if args.has("--speculative") || draft_path.is_some() { 5 } else { 0 };
    let speculative_draft: usize = args.num(&["--speculative-draft"], default_draft)?;
    let opts = GenOptions {
        max_new_tokens: args.num(&["-n"], 64)?,
        add_bos: !args.has("--no-bos"),
        parse_special: !args.has("--no-special"),
        stop_at_eos: true,
        speculative_draft,
    };
    print!("{prompt}");
    let out = std::io::stdout();
    let mut emit = |t: &str| {
        let mut l = out.lock();
        let _ = l.write_all(t.as_bytes());
        let _ = l.flush();
        true
    };
    let stats = if let Some(p) = draft_path {
        let draft_model = Model::open_with_options(p, args.has("--repack"))?;
        let mut draft_session = Session::new_with_kv_f16(&draft_model, n_ctx, args.has("--kv-f16"))?;
        generate_with_draft(&mut session, &mut draft_session, &tok, prompt, &opts, &mut sampler, &mut emit)?
    } else {
        generate(&mut session, &tok, prompt, &opts, &mut sampler, &mut emit)?
    };
    println!();
    if args.has("--stats") {
        eprint!(
            "prompt: {} tokens, {:.1} tok/s | generated: {} tokens, {:.1} tok/s | kernels: {} | threads: {}",
            stats.prompt_tokens,
            stats.prefill_tps(),
            stats.generated_tokens,
            stats.decode_tps(),
            quant::kernel_name(),
            rayon::current_num_threads()
        );
        if stats.spec_drafted > 0 {
            eprint!(" | spec: {}/{}", stats.spec_accepted, stats.spec_drafted);
        }
        eprintln!();
    }
    Ok(())
}

fn cmd_tokenize(args: &Args) -> Result<()> {
    let (_, tok) = load(args)?;
    let text = args.get(&["-p", "--prompt"]).ok_or_else(|| Error::Invalid("missing -p <text>".into()))?;
    let ids = tok.encode(text, !args.has("--no-bos"), !args.has("--no-special"));
    println!("{}", serde_json::to_string(&ids).unwrap());
    Ok(())
}

fn cmd_logits(args: &Args) -> Result<()> {
    let (model, tok) = load(args)?;
    let ids: Vec<u32> = if let Some(s) = args.get(&["--ids"]) {
        s.split(',')
            .map(|x| x.trim().parse::<u32>().map_err(|_| Error::Invalid(format!("bad token id '{x}'"))))
            .collect::<Result<_>>()?
    } else if let Some(p) = args.get(&["-p", "--prompt"]) {
        tok.encode(p, true, true)
    } else {
        return Err(Error::Invalid("give --ids or -p".into()));
    };
    let all = model.all_logits(&ids, args.num(&["--ctx"], 2048)?)?;
    let rows: Vec<&Vec<f32>> =
        if args.has("--all") { all.iter().collect() } else { all.last().into_iter().collect() };
    println!("{}", serde_json::json!({"tokens": ids, "n_vocab": model.cfg.vocab_size, "logits": rows}));
    Ok(())
}

fn cmd_greedy(args: &Args) -> Result<()> {
    init_threads(args)?;
    let (model, tok) = load(args)?;
    let ids: Vec<u32> = if let Some(s) = args.get(&["--ids"]) {
        s.split(',')
            .map(|x| x.trim().parse::<u32>().map_err(|_| Error::Invalid(format!("bad token id '{x}'"))))
            .collect::<Result<_>>()?
    } else if let Some(p) = args.get(&["-p", "--prompt"]) {
        tok.encode(p, true, true)
    } else {
        return Err(Error::Invalid("give --ids or -p".into()));
    };
    let n: usize = args.num(&["-n"], 64)?;
    let n_ctx: usize = args.num(&["--ctx"], 2048)?.min(model.cfg.ctx_len).max(ids.len() + n);
    let mut session = Session::new(&model, n_ctx)?;
    let mut sampler = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
    let opts = GenOptions {
        max_new_tokens: n,
        add_bos: false,
        parse_special: false,
        stop_at_eos: false,
        speculative_draft: 0,
    };
    let stats = greedy_run(&mut session, &tok, &ids, &opts, &mut sampler, &mut |_| true)?;
    println!("{}", serde_json::json!({"prompt": ids, "generated": stats.generated_ids}));
    Ok(())
}

fn cmd_bench(args: &Args) -> Result<()> {
    init_threads(args)?;
    let path = args.model_path()?;
    let repack = args.has("--repack");
    let model = Model::open_with_options(path, repack)?;
    let repacked_bytes = model.repacked_bytes();
    let (pp, tg, reps): (usize, usize, usize) =
        (args.num(&["--pp"], 64)?, args.num(&["--tg"], 64)?, args.num(&["--reps"], 3)?);
    let n_ctx = (pp + tg + 1).min(model.cfg.ctx_len);
    let vocab = model.cfg.vocab_size as u32;
    let (mut best_pp, mut best_tg) = (0f64, 0f64);
    for _ in 0..reps.max(1) {
        let mut s = Session::new_with_kv_f16(&model, n_ctx, args.has("--kv-f16"))?;
        let t0 = Instant::now();
        let ids: Vec<u32> = (0..pp.min(n_ctx)).map(|i| 1 + (i as u32 % (vocab - 1).max(1))).collect();
        let last = ids.last().copied().unwrap_or(1);
        s.prefill(&ids)?;
        best_pp = best_pp.max(pp.min(n_ctx) as f64 / t0.elapsed().as_secs_f64());
        let t1 = Instant::now();
        let mut n = 0;
        let mut tokv = last % vocab;
        while n < tg && s.pos() < n_ctx {
            let l = s.forward(tokv)?;
            tokv = argmax(l);
            n += 1;
        }
        best_tg = best_tg.max(n as f64 / t1.elapsed().as_secs_f64());
    }
    if args.has("--json") {
        println!(
            "{}",
            serde_json::json!({"model": path, "kernels": quant::kernel_name(), "threads": rayon::current_num_threads(),
                               "repack": repack, "repacked_bytes": repacked_bytes,
                               "pp_tokens": pp, "tg_tokens": tg, "pp_tok_s": best_pp, "tg_tok_s": best_tg})
        );
    } else {
        println!("kernels={} threads={} repack={} ({:.1} MiB) | prefill {pp} tok: {best_pp:.1} tok/s | decode {tg} tok: {best_tg:.1} tok/s (best of {reps})",
                 quant::kernel_name(), rayon::current_num_threads(), repack, repacked_bytes as f64 / 1048576.0);
    }
    Ok(())
}

fn cmd_serve(args: &Args) -> Result<()> {
    init_threads(args)?;
    let (model, tok) = load(args)?;
    let addr = args.get(&["--addr"]).cloned().unwrap_or_else(|| "127.0.0.1:8080".into());
    let api_key = args
        .get(&["--api-key"])
        .cloned()
        .or_else(|| std::env::var("TINYLLM_API_KEY").ok())
        .filter(|k| !k.is_empty());
    let loopback = addr.starts_with("127.") || addr.starts_with("localhost") || addr.starts_with("[::1]");
    if !loopback && api_key.is_none() {
        return Err(Error::Invalid("refusing to listen on a non-loopback address without --api-key".into()));
    }
    let opts = ServerOptions {
        model_name: args.get(&["--model-name"]).cloned().unwrap_or_else(|| "tinyllm".into()),
        api_key,
        max_tokens_cap: args.num(&["--max-tokens"], 512)?,
        n_ctx: args.num(&["--ctx"], 2048)?,
        ..ServerOptions::default()
    };
    let listener = TcpListener::bind(&addr)?;
    eprintln!(
        "tinyllm listening on http://{} (POST /v1/completions, POST /v1/chat/completions, GET /v1/models, GET /health)",
        listener.local_addr()?
    );
    serve(listener, Arc::new(AppState::new(model, tok, opts).with_kv_f16(args.has("--kv-f16"))))?;
    Ok(())
}

fn cmd_chat(args: &Args) -> Result<()> {
    init_threads(args)?;
    let (model, tok) = load(args)?;
    let tmpl = ChatTemplate::from_gguf(model.gguf(), &tok)?;
    let n_ctx: usize = args.num(&["--ctx"], 2048)?.min(model.cfg.ctx_len);
    let max_new: usize = args.num(&["-n"], 256)?;
    let mut sampler = Sampler::new(SamplerParams {
        temperature: args.num(&["--temp"], 0.8)?,
        top_k: args.num(&["--top-k"], 40)?,
        top_p: args.num(&["--top-p"], 0.95)?,
        repeat_penalty: args.num(&["--repeat-penalty"], 1.0)?,
        repeat_last_n: 64,
        seed: args.num(&["--seed"], 0x5eed)?,
    });
    let stop_ids = tmpl.stop_token_ids(&tok);
    let stop_strings = tmpl.stop_strings();
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = args.get(&["--system"]) {
        if !sys.is_empty() {
            history.push(ChatMessage::new("system", sys));
        }
    }

    let stdin = std::io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut line = String::new();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        line.clear();
        if stdin_lock.read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let prompt = line.trim_end_matches(&['\r', '\n'][..]);
        if prompt.is_empty() {
            continue;
        }
        history.push(ChatMessage::new("user", prompt));

        let budget = n_ctx.saturating_sub(max_new.min(n_ctx / 2)).max(1);
        let prompt_ids = tmpl.encode_fitting(&tok, &mut history, budget)?;
        let avail = n_ctx.saturating_sub(prompt_ids.len());
        let opts = GenOptions {
            max_new_tokens: max_new.min(avail).max(1),
            add_bos: true,
            parse_special: false,
            stop_at_eos: true,
            speculative_draft: if args.has("--speculative") { 5 } else { 0 },
        };
        let mut session = Session::new_with_kv_f16(&model, n_ctx, args.has("--kv-f16"))?;
        let mut filter = StopFilter::new(stop_strings.clone());
        let mut reply = String::new();
        let mut stopped = false;
        let out = std::io::stdout();
        run_with_stops(&mut session, &tok, &prompt_ids, &opts, &stop_ids, &mut sampler, &mut |t| {
            let (chunk, cut) = filter.push(t);
            if !chunk.is_empty() {
                reply.push_str(&chunk);
                let mut l = out.lock();
                let _ = l.write_all(chunk.as_bytes());
                let _ = l.flush();
            }
            if cut {
                stopped = true;
                return false;
            }
            true
        })?;
        if !stopped {
            let rest = filter.finish();
            if !rest.is_empty() {
                reply.push_str(&rest);
                print!("{rest}");
                std::io::stdout().flush()?;
            }
        }
        println!();
        history.push(ChatMessage::new("assistant", reply));
    }
    Ok(())
}

fn run() -> Result<()> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = Args::parse(&raw)?;
    match args.pos.first().map(String::as_str) {
        Some("info") => cmd_info(&args),
        Some("gen") => cmd_gen(&args),
        Some("chat") => cmd_chat(&args),
        Some("tokenize") => cmd_tokenize(&args),
        Some("logits") => cmd_logits(&args),
        Some("greedy") => cmd_greedy(&args),
        Some("bench") => cmd_bench(&args),
        Some("serve") => cmd_serve(&args),
        Some("mcp") => cmd_mcp(&args),
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

#[cfg(feature = "mcp")]
fn cmd_mcp(args: &Args) -> Result<()> {
    use tinyllm::mcp::{
        is_loopback_addr, serve_http, serve_stdio, validate_http_security, McpOptions, McpState,
    };

    init_threads(args)?;
    let (model, tok) = load(args)?;
    let http_addr = args.get(&["--http"]).cloned();
    let token = args
        .get(&["--token", "--api-key"])
        .cloned()
        .or_else(|| std::env::var("TINYLLM_MCP_TOKEN").ok())
        .or_else(|| std::env::var("TINYLLM_API_KEY").ok())
        .filter(|k| !k.is_empty());
    if let Some(addr) = &http_addr {
        validate_http_security(addr, token.as_deref())?;
    } else if let Some(t) = &token {
        if t.len() < 32 {
            return Err(Error::Invalid("MCP bearer token must be at least 32 characters".into()));
        }
    }
    let opts = McpOptions {
        bearer_token: token,
        n_ctx: args.num(&["--ctx"], 2048)?,
        max_tokens_cap: args.num(&["--max-tokens"], 512)?,
        call_timeout: std::time::Duration::from_millis(args.num(&["--timeout-ms"], 30_000)?),
        kv_f16: args.has("--kv-f16"),
        loopback_only: http_addr.as_deref().is_some_and(is_loopback_addr),
        ..McpOptions::default()
    };
    let state = Arc::new(McpState::new(model, tok, opts));
    if let Some(addr) = http_addr {
        let listener = TcpListener::bind(&addr)?;
        eprintln!("tinyllm mcp listening on http://{}/mcp (stateless 2026-07-28)", listener.local_addr()?);
        serve_http(listener, state)?;
    } else {
        serve_stdio(state)?;
    }
    Ok(())
}

#[cfg(not(feature = "mcp"))]
fn cmd_mcp(_args: &Args) -> Result<()> {
    Err(Error::Invalid("MCP support is disabled in this build; recompile with `--features mcp`".into()))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
