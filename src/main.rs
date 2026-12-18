use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use hmmpack::{Kind, hmmio};

const USAGE: &str = "\
hmmpack - compact, lossless compression of HMMER3 profile HMMs

usage:
  hmmpack encode <model.hmm> <model.hmmz>     compress one model
  hmmpack decode <model.hmmz> <model.hmm>     decompress one model
  hmmpack verify <models.hmm> [threads]       round-trip every model in a file and report sizes
";

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = match a.as_slice() {
        ["encode", i, o] => encode(i, o),
        ["decode", i, o] => decode(i, o),
        ["verify", i] => verify(i, 0),
        ["verify", i, t] => t.parse().map_err(Into::into).and_then(|t| verify(i, t)),
        ["-V"] | ["--version"] => {
            emit(&format!("hmmpack {}\n", env!("CARGO_PKG_VERSION")))
        }
        _ => {
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hmmpack: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Write to stdout; a reader that stops early (`hmmpack verify ... | head`) is not an error.
fn emit(s: &str) -> Res<()> {
    match std::io::stdout().lock().write_all(s.as_bytes()) {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        r => Ok(r?),
    }
}

fn encode(input: &str, output: &str) -> Res<()> {
    std::fs::write(output, hmmpack::encode(&std::fs::read(input)?)?)?;
    Ok(())
}

fn decode(input: &str, output: &str) -> Res<()> {
    std::fs::write(output, hmmpack::decode(&std::fs::read(input)?)?)?;
    Ok(())
}

fn threads(n: usize) -> usize {
    if n > 0 { n } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }
}

/// Run `f` over `items` on several threads, keeping the order of results.
fn par_map<T: Sync, R: Send>(items: &[T], nthreads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut parts: Vec<(usize, R)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads(nthreads).min(items.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            return out;
                        }
                        out.push((i, f(&items[i])));
                    }
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    parts.sort_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

fn verify(input: &str, nthreads: usize) -> Res<()> {
    struct One {
        text: usize,
        blob: usize,
        kind: Kind,
        identical: bool,
        sizes: BTreeMap<&'static str, usize>,
        reason: Option<String>,
        enc: f64,
        dec: f64,
        error: Option<String>,
    }
    let data = std::fs::read(input)?;
    let models = hmmio::split_models(&data);
    let wall = Instant::now();
    let results = par_map(&models, nthreads, |m| {
        let t0 = Instant::now();
        let enc = hmmpack::encode_with_info(m);
        let t1 = Instant::now();
        let mut one = One {
            text: m.len(),
            blob: 0,
            kind: Kind::Fallback,
            identical: false,
            sizes: BTreeMap::new(),
            reason: None,
            enc: (t1 - t0).as_secs_f64(),
            dec: 0.0,
            error: None,
        };
        match enc {
            Err(e) => one.error = Some(e.to_string()),
            Ok((blob, info)) => {
                let t2 = Instant::now();
                match hmmpack::decode(&blob) {
                    Err(e) => one.error = Some(e.to_string()),
                    Ok(back) => {
                        one.dec = t2.elapsed().as_secs_f64();
                        one.identical = back == *m;
                        if !hmmio::tokens(&back).eq(hmmio::tokens(m)) {
                            one.error = Some("decoded fields differ from the input".into());
                        }
                    }
                }
                one.blob = blob.len();
                one.kind = info.kind;
                one.sizes = info.sizes;
                one.reason = info.reason;
            }
        }
        one
    });
    let n = results.len();
    let mut rep = String::new();
    let count = |k: Kind| results.iter().filter(|r| r.kind == k && r.error.is_none()).count();
    let errors: Vec<&One> = results.iter().filter(|r| r.error.is_some()).collect();
    let (text, blob): (usize, usize) = results.iter().fold((0, 0), |a, r| (a.0 + r.text, a.1 + r.blob));
    writeln!(rep, "models {n}: structured {}, plain-smaller {}, fallback {}, errors {}", count(Kind::Structured), count(Kind::PlainSmaller), count(Kind::Fallback), errors.len())?;
    writeln!(rep, "byte-identical after decode: {}", results.iter().filter(|r| r.identical).count())?;
    writeln!(rep, "text {text} bytes, blobs {blob} bytes, ratio {:.2}", text as f64 / blob.max(1) as f64)?;
    writeln!(
        rep,
        "encode {:.1} ms/model, decode {:.2} ms/model (per thread); wall {:.1} s",
        results.iter().map(|r| r.enc).sum::<f64>() * 1e3 / n.max(1) as f64,
        results.iter().map(|r| r.dec).sum::<f64>() * 1e3 / n.max(1) as f64,
        wall.elapsed().as_secs_f64()
    )?;
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &results {
        for (k, v) in &r.sizes {
            *groups.entry(k).or_default() += v;
        }
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1));
    for (k, v) in groups {
        writeln!(rep, "  {k:9} {v:12} {:5.1}%", 100.0 * v as f64 / blob.max(1) as f64)?;
    }
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for r in results.iter().filter_map(|r| r.reason.as_deref()) {
        *reasons.entry(r).or_default() += 1;
    }
    for (r, c) in reasons {
        writeln!(rep, "  fallback x{c}: {r}")?;
    }
    for e in errors.iter().take(5) {
        writeln!(rep, "  ERROR: {}", e.error.as_deref().unwrap())?;
    }
    emit(&rep)?;
    if errors.is_empty() { Ok(()) } else { Err(format!("{} models failed verification", errors.len()).into()) }
}
