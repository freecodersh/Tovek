//! Native `validate-folder` — the in-process replacement for `validate_all.sh`.
//!
//! Pipeline:
//!   A. discover + decompile every `*.lua` in parallel (shared decompile core),
//!      writing `.luau` outputs and capturing per-file line-count + `goto` flag;
//!   B. one batched `luau-analyze --formatter=plain <all OK outputs>` (chunked
//!      only if the Windows command line would overflow);
//!   C. attribute each diagnostic line back to its file and classify it
//!      (parse-error / local-scope) entirely in-process;
//!   D. run the backgroundMusic regression check, print the byte-for-byte
//!      summary + dump sections, and return the exit code.
//!
//! This is a *Luau gate*, not Lua 5.x: `continue` is valid, `goto`/`::label::`
//! are flagged. Parse errors are detected via `luau-analyze`'s own
//! `SyntaxError` diagnostics (verified equivalent to `luau-ast`'s parse gate),
//! so `luau-ast` — which only ever processes its first argument and cannot be
//! batched — is not used here.

use crate::decompile_core::{
    Outcome, acquire_output_generation_lock, build_work, invalidate_analysis_manifest,
    precreate_dirs, process_one_capture, size_pool,
};
use luau_lifter::DecompileOptions;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(PartialEq, Clone, Copy)]
enum Status {
    Ok,
    Skipped,
    DecodeFail,
    DecompileFail,
}

#[derive(Clone, Copy)]
enum Solver {
    New,
    Old,
}

struct FileRecord {
    rel: String,
    output: PathBuf,
    status: Status,
    fail_detail: String,
    line_count: usize,
    has_goto: bool,
    parse_error: bool,
    parse_lines: Vec<String>,
    scope_lines: Vec<String>,
    leaked_v: bool,
}

/// Run the native validator. `analyze_arg`/`tool_dir` come from CLI flags.
pub fn run(
    src: &Path,
    out: &Path,
    key: u8,
    threads: usize,
    verbose: bool,
    options: DecompileOptions,
    analyze_arg: Option<&Path>,
    tool_dir: Option<&Path>,
    old_solver: bool,
) -> i32 {
    let start = Instant::now();
    let solver = if old_solver { Solver::Old } else { Solver::New };

    let analyze = resolve_analyze(analyze_arg, tool_dir);
    if !analyze.is_file() {
        eprintln!(
            "luau-analyze executable not found: {} (set LUAU_ANALYZE or pass --analyze/--tool-dir)",
            analyze.display()
        );
        return 2;
    }

    let (_src_root, out_root, mut work, discovery_failures) = match build_work(src, out) {
        Ok(t) => t,
        Err(code) => return code,
    };
    for failure in &discovery_failures {
        eprintln!("FAIL {}\n      {}", failure.rel, failure.message);
    }
    work.sort_by(|a, b| a.rel.as_bytes().cmp(b.rel.as_bytes()));

    if work.is_empty() {
        eprintln!("no .lua files found under {}", src.display());
    }

    let generation_lock = match acquire_output_generation_lock(&out_root) {
        Ok(lock) => lock,
        Err(error) => {
            eprintln!("error: acquire output generation lock: {error}");
            return 2;
        }
    };
    if let Err(code) = precreate_dirs(&work) {
        return code;
    }
    if !work.is_empty() {
        if let Err(error) = invalidate_analysis_manifest(generation_lock.output_root()) {
            eprintln!("error: invalidate previous analysis manifest: {error}");
            return 2;
        }
    }
    size_pool(threads);

    let mut records: Vec<FileRecord> = work
        .par_iter()
        .map_init(Vec::<u8>::new, |b64, w| {
            let (outcome, source) = process_one_capture(w, key, b64, false, options);
            let mut rec = FileRecord {
                rel: w.rel.clone(),
                output: w.output.clone(),
                status: Status::Ok,
                fail_detail: String::new(),
                line_count: 0,
                has_goto: false,
                parse_error: false,
                parse_lines: Vec::new(),
                scope_lines: Vec::new(),
                leaked_v: false,
            };
            match outcome {
                Outcome::Ok => {
                    let s = source.unwrap_or_default();
                    rec.line_count = s.bytes().filter(|&b| b == b'\n').count() + 1;
                    rec.has_goto = has_goto(&s);
                    rec.status = Status::Ok;
                }
                Outcome::Skipped => rec.status = Status::Skipped,
                Outcome::Fail(reason) => {
                    if reason.starts_with("base64:") {
                        rec.status = Status::DecodeFail;
                    } else {
                        rec.status = Status::DecompileFail;
                        rec.fail_detail = reason.lines().next().unwrap_or("").to_string();
                    }
                }
            }
            rec
        })
        .collect();

    let ok: Vec<(&Path, usize)> = records
        .iter()
        .filter(|r| r.status == Status::Ok)
        .map(|r| (r.output.as_path(), r.line_count))
        .collect();
    let analyze_lines = match run_analyze_phase(&analyze, &ok, solver) {
        Ok(lines) => lines,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    drop(ok);

    let mut path_map: FxHashMap<String, usize> = FxHashMap::default();
    for (i, r) in records.iter().enumerate() {
        if r.status == Status::Ok {
            path_map.insert(r.output.to_string_lossy().replace('\\', "/"), i);
        }
    }

    for line in &analyze_lines {
        let Some(path) = attribute_path(line) else {
            continue;
        };
        let Some(&idx) = path_map.get(path) else {
            continue;
        };
        let rec = &mut records[idx];
        if line.contains("SyntaxError") {
            rec.parse_error = true;
            if rec.parse_lines.len() < 6 {
                rec.parse_lines.push(line.clone());
            }
        }
        if scope_matches(line) {
            rec.scope_lines.push(line.clone());
        }
        if line.contains("Unknown global 'v'") {
            rec.leaked_v = true;
        }
    }

    let regression_msg = check_bgm_regression(&records);

    let mut valid = 0usize;
    let mut invalid = 0usize;
    let mut skipped_no_bytecode = 0usize;
    let mut decode_fail = 0usize;
    let mut decompile_fail = 0usize;
    let mut goto_files = 0usize;
    let mut scope_files = 0usize;
    let mut total_lines = 0usize;

    for r in &records {
        match r.status {
            Status::Skipped => skipped_no_bytecode += 1,
            Status::DecodeFail => decode_fail += 1,
            Status::DecompileFail => decompile_fail += 1,
            Status::Ok => {
                total_lines += r.line_count;
                if r.has_goto {
                    goto_files += 1;
                }
                if r.parse_error {
                    invalid += 1;
                } else {
                    valid += 1;
                }
                if !r.scope_lines.is_empty() {
                    scope_files += 1;
                }
            }
        }
    }
    let regression_fail = usize::from(regression_msg.is_some());

    let mut problem_lines: Vec<String> = Vec::new();
    let mut goto_lines: Vec<String> = Vec::new();
    let mut scope_report: Vec<String> = Vec::new();
    for r in &records {
        match r.status {
            Status::DecodeFail => problem_lines.push(format!("DECODE-FAIL {}", r.rel)),
            Status::DecompileFail => {
                problem_lines.push(format!("DECOMPILE-FAIL {} {}", r.rel, r.fail_detail));
            }
            Status::Ok => {
                if r.parse_error {
                    problem_lines.push(format!("INVALID {}", r.rel));
                    for l in r.parse_lines.iter().take(6) {
                        problem_lines.push(format!("  {l}"));
                    }
                }
                if r.has_goto {
                    goto_lines.push(r.rel.clone());
                }
                if !r.scope_lines.is_empty() {
                    scope_report.push(r.rel.clone());
                    for l in r.scope_lines.iter().take(5) {
                        scope_report.push(format!("  {l}"));
                    }
                }
            }
            Status::Skipped => {}
        }
    }

    println!(
        "VALID={valid} INVALID={invalid} SKIP_NO_BYTECODE={skipped_no_bytecode} \
DECODE_FAIL={decode_fail} DECOMPILE_FAIL={decompile_fail} goto-files={goto_files} \
scope-files={scope_files} regression-fail={regression_fail} total-output-lines={total_lines}"
    );

    if !problem_lines.is_empty() {
        println!("--- parse/decompile problems ---");
        for l in problem_lines.iter().take(80) {
            println!("{l}");
        }
    }
    if !goto_lines.is_empty() {
        println!("--- goto files ---");
        for l in goto_lines.iter().take(80) {
            println!("{l}");
        }
    }
    if !scope_report.is_empty() {
        println!("--- generic local scope warnings ---");
        for l in scope_report.iter().take(120) {
            println!("{l}");
        }
    }
    if let Some(msg) = &regression_msg {
        println!("--- regressions ---");
        println!("{msg}");
    }

    if verbose {
        let secs = start.elapsed().as_secs_f64();
        eprintln!(
            "validate-folder: {} files in {secs:.2}s ({} threads)",
            records.len(),
            rayon::current_num_threads()
        );
    }

    if !discovery_failures.is_empty()
        || invalid != 0
        || decode_fail != 0
        || decompile_fail != 0
        || goto_files != 0
        || scope_files != 0
        || regression_fail != 0
    {
        1
    } else {
        0
    }
}

fn resolve_analyze(analyze_arg: Option<&Path>, tool_dir: Option<&Path>) -> PathBuf {
    if let Some(p) = analyze_arg {
        return p.to_path_buf();
    }
    if let Ok(p) = std::env::var("LUAU_ANALYZE") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Some(d) = tool_dir {
        return d.join("luau-analyze.exe");
    }
    resolve_root().join("luau-tools").join("luau-analyze.exe")
}

fn resolve_root() -> PathBuf {
    if let Ok(r) = std::env::var("MEDAL_ROOT") {
        let p = PathBuf::from(r);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("BytecodeTest").is_dir() && cwd.join("medal-decompiler").is_dir() {
            return cwd;
        }
    }
    PathBuf::from("D:/Medal")
}

fn run_analyze_phase(
    analyze: &Path,
    ok: &[(&Path, usize)],
    solver: Solver,
) -> Result<Vec<String>, String> {
    if ok.is_empty() {
        return Ok(Vec::new());
    }
    if ok.len() < 2 {
        let paths: Vec<&Path> = ok.iter().map(|&(p, _)| p).collect();
        return run_analyze_chunked(analyze, &paths, solver);
    }

    let heavy_idx = ok
        .iter()
        .enumerate()
        .max_by_key(|entry| entry.1.1)
        .map(|(i, _)| i)
        .unwrap();
    let heavy: [&Path; 1] = [ok[heavy_idx].0];
    let rest: Vec<&Path> = ok
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != heavy_idx)
        .map(|(_, &(p, _))| p)
        .collect();

    let (r_heavy, r_rest) = rayon::join(
        || run_analyze_chunked(analyze, &heavy, solver),
        || run_analyze_chunked(analyze, &rest, solver),
    );
    let mut lines = r_heavy?;
    lines.extend(r_rest?);
    Ok(lines)
}

fn run_analyze_chunked(
    analyze: &Path,
    files: &[&Path],
    solver: Solver,
) -> Result<Vec<String>, String> {
    const LIMIT: usize = 30_000;
    let base = analyze.as_os_str().len() + "--formatter=plain --solver=old".len() + 8;

    let mut lines = Vec::new();
    let mut chunk: Vec<&Path> = Vec::new();
    let mut len = base;
    for &f in files {
        let flen = f.as_os_str().len() + 3;
        if !chunk.is_empty() && len + flen > LIMIT {
            invoke_analyze(analyze, &chunk, solver, &mut lines)?;
            chunk.clear();
            len = base;
        }
        chunk.push(f);
        len += flen;
    }
    if !chunk.is_empty() {
        invoke_analyze(analyze, &chunk, solver, &mut lines)?;
    }
    Ok(lines)
}

fn invoke_analyze(
    analyze: &Path,
    files: &[&Path],
    solver: Solver,
    out: &mut Vec<String>,
) -> Result<(), String> {
    let mut cmd = Command::new(analyze);
    cmd.arg("--formatter=plain");
    if let Solver::Old = solver {
        cmd.arg("--solver=old");
    }
    let result = cmd
        .args(files.iter().map(|p| p.as_os_str()))
        .stdin(Stdio::null())
        .output();
    match result {
        Ok(o) => collect_analyze_output(analyze, &o, out),
        Err(e) => Err(format!(
            "failed to run luau-analyze {}: {e}",
            analyze.display()
        )),
    }
}

fn collect_analyze_output(analyze: &Path, o: &std::process::Output, out: &mut Vec<String>) -> Result<(), String> {
    if !o.status.success() {
        let stderr = String::from_utf8_lossy(&o.stderr);
        let excerpt: Vec<&str> = stderr.lines().take(3).collect();
        return Err(format!(
            "luau-analyze {} did not complete ({}): {}",
            analyze.display(),
            o.status,
            excerpt.join(" | ")
        ));
    }
    for buf in [&o.stdout, &o.stderr] {
        for l in String::from_utf8_lossy(buf).lines() {
            out.push(l.to_string());
        }
    }
    Ok(())
}

fn attribute_path(line: &str) -> Option<&str> {
    let idx = line.find(".luau:")?;
    Some(&line[..idx + ".luau".len()])
}

#[inline]
fn is_word_byte(c: u8) -> bool {
    c == b'_' || c.is_ascii_alphanumeric()
}

fn has_goto(src: &str) -> bool {
    let code = code_only(src.as_bytes());
    let b = code.as_slice();
    let word = |at: usize| at < b.len() && is_word_byte(b[at]);
    let goto = b.windows(4).enumerate()
        .any(|(at, window)| window == b"goto" && (at == 0 || !word(at - 1)) && !word(at + 4));
    goto || has_label(b)
}

fn code_only(src: &[u8]) -> Vec<u8> {
    fn long_open(b: &[u8], at: usize) -> Option<usize> {
        let level = b.get(at + 1..)?.iter().take_while(|&&c| c == b'=').count();
        (b.get(at) == Some(&b'[') && b.get(at + 1 + level) == Some(&b'[')).then_some(level)
    }
    fn long_close(b: &[u8], mut at: usize, level: usize) -> usize {
        while at < b.len() {
            if b[at] == b']' && b.get(at + 1 + level) == Some(&b']') && b[at + 1..at + 1 + level].iter().all(|&c| c == b'=') {
                return at + 2 + level;
            }
            at += 1;
        }
        b.len()
    }
    fn string_end(b: &[u8], mut at: usize) -> usize {
        let quote = b[at];
        at += 1;
        while at < b.len() {
            match b[at] {
                b'\\' => at += 2,
                c if c == quote => return at + 1,
                b'{' if quote == b'`' => at = code_end(b, at + 1, true, &mut |_, _| {}) + 1,
                b'\n' if quote != b'`' => return at,
                _ => at += 1,
            }
        }
        b.len()
    }
    fn code_end(b: &[u8], mut at: usize, in_hole: bool, skipped: &mut dyn FnMut(usize, usize)) -> usize {
        let mut depth = 0usize;
        while at < b.len() {
            let start = at;
            match b[at] {
                b'-' if b.get(at + 1) == Some(&b'-') => {
                    at = match long_open(b, at + 2) {
                        Some(level) => long_close(b, at + 2, level),
                        None => b[at..].iter().position(|&c| c == b'\n').map_or(b.len(), |n| at + n),
                    };
                }
                b'[' if long_open(b, at).is_some() => at = long_close(b, at, long_open(b, at).unwrap()),
                b'"' | b'\'' | b'`' => at = string_end(b, at),
                b'{' => {
                    depth += 1;
                    at += 1;
                    continue;
                }
                b'}' if in_hole && depth == 0 => return at,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    at += 1;
                    continue;
                }
                _ => {
                    at += 1;
                    continue;
                }
            }
            skipped(start, at);
        }
        b.len()
    }
    let mut out = src.to_vec();
    code_end(src, 0, false, &mut |from, to| {
        for byte in &mut out[from..to.min(src.len())] {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
    });
    out
}

fn has_label(b: &[u8]) -> bool {
    let n = b.len();
    let mut i = 0;
    while i + 1 < n {
        if b[i] == b':' && b[i + 1] == b':' {
            let mut j = i + 2;
            if j < n && (b[j] == b'_' || b[j].is_ascii_alphabetic()) {
                j += 1;
                while j < n && is_word_byte(b[j]) {
                    j += 1;
                }
                if j + 1 < n && b[j] == b':' && b[j + 1] == b':' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn scope_matches(line: &str) -> bool {
    contains_temp(line, "Unknown global '", true)
        || contains_temp(line, "LocalShadow: Variable '", false)
}

fn contains_temp(line: &str, needle: &str, allow_underscore: bool) -> bool {
    let mut start = 0;
    while let Some(rel) = line[start..].find(needle) {
        let after = line[start + rel + needle.len()..].as_bytes();
        if temp_name_then_quote(after, allow_underscore) {
            return true;
        }
        start += rel + needle.len();
    }
    false
}

fn temp_name_then_quote(b: &[u8], allow_underscore: bool) -> bool {
    if b.is_empty() {
        return false;
    }
    if allow_underscore && b[0] == b'_' {
        return b.len() >= 2 && b[1] == b'\'';
    }
    if b[0] == b'v' || b[0] == b'p' {
        let mut i = 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        return i < b.len() && b[i] == b'\'';
    }
    false
}


fn check_bgm_regression(records: &[FileRecord]) -> Option<String> {
    const TARGET: &str = "Client/backgroundMusic.client.lua";
    let rec = records
        .iter()
        .find(|r| r.rel == TARGET && r.status == Status::Ok)?;

    let out_text = std::fs::read_to_string(&rec.output).ok()?;

    if !out_text.lines().any(is_hoisted_local) {
        return Some(format!(
            "REGRESSION {TARGET} missing hoisted loop local declaration"
        ));
    }
    if out_text.lines().any(is_inner_random_decl) {
        return Some(format!(
            "REGRESSION {TARGET} still declares random sound inside inner loop"
        ));
    }
    if rec.leaked_v {
        return Some(format!("REGRESSION {TARGET} analyzer still sees leaked v"));
    }
    None
}

fn is_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    if !(b[0] == b'_' || b[0].is_ascii_alphabetic()) {
        return false;
    }
    b[1..].iter().all(|&c| is_word_byte(c))
}

fn is_hoisted_local(line: &str) -> bool {
    let l = line.strip_suffix('\r').unwrap_or(line);
    match l.strip_prefix("\tlocal ") {
        Some(rest) => is_ident(rest),
        None => false,
    }
}

fn is_inner_random_decl(line: &str) -> bool {
    let l = line.strip_suffix('\r').unwrap_or(line);
    let Some(rest) = l.strip_prefix("\t\tlocal ") else {
        return false;
    };
    match rest.find(" = children[math.random") {
        Some(eq) => is_ident(&rest[..eq]),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn output(code: i32, stderr: &str) -> std::process::Output {
        #[cfg(windows)]
        let status = std::os::windows::process::ExitStatusExt::from_raw(code as u32);
        #[cfg(unix)]
        let status = std::os::unix::process::ExitStatusExt::from_raw(code << 8);
        std::process::Output { status, stdout: b"a.luau:1:1: SyntaxError: x".to_vec(), stderr: stderr.as_bytes().to_vec() }
    }

    #[test]
    fn goto_in_strings_and_comments_is_not_code() {
        for source in [
            "print(\"goto\")",
            "return \"::x::\"",
            "return 'goto'",
            "-- goto label\nprint(1)",
            "--[[ goto ::x:: ]] print(1)",
            "local s = [==[goto x ::y::]==]",
            "print(`a{\"goto\"}b{({1})[1]}`)",
            "print(\"a\\\"goto\")",
        ] {
            assert!(!has_goto(source), "{source}");
        }
        for source in ["goto continue_1", "do end ::label_1::", "print('x') goto y", "local s = \"a\" goto z"] {
            assert!(has_goto(source), "{source}");
        }
    }

    #[test]
    fn an_analyzer_that_did_not_complete_is_an_error() {
        let analyze = Path::new("luau-analyze");
        let mut lines = Vec::new();
        assert!(collect_analyze_output(analyze, &output(0, ""), &mut lines).is_ok());
        assert_eq!(lines, ["a.luau:1:1: SyntaxError: x"]);
        for code in [1, 2, 134] {
            let mut lines = Vec::new();
            let error = collect_analyze_output(analyze, &output(code, "Error: bad config"), &mut lines).unwrap_err();
            assert!(error.contains("did not complete") && error.contains("bad config"), "{error}");
            assert!(lines.is_empty());
        }
    }
}
