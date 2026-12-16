mod batch;
mod decompile_core;
mod decompile_cache;
mod validate;

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[cfg(not(feature = "dhat-heap"))]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(about, version = "V2.7", author)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    DecompileFolder(FolderArgs),
    ValidateFolder(ValidateArgs),
}

#[derive(clap::Args, Debug)]
struct FolderArgs {
    src: PathBuf,
    out: PathBuf,
    #[arg(short = 'e', long)]
    encoded: bool,
    #[arg(short, long, default_value_t = 203)]
    key: u8,
    #[arg(short, long, default_value_t = 0)]
    threads: usize,
    #[arg(short, long)]
    verbose: bool,
    #[arg(long)]
    dont_reuse_var: bool,
    #[arg(long)]
    no_synth_helpers: bool,
    #[arg(long)]
    assume_no_nan: bool,
    #[arg(long)]
    synthesize_arithmetic_loops: bool,
    #[arg(long)]
    strict_no_synthetic_control: bool,
    #[arg(long, conflicts_with = "strict_no_synthetic_control")]
    allow_certified_dispatcher: bool,
    #[arg(long)]
    emit_upvalue_analysis: bool,
    #[arg(long)]
    emit_binding_provenance: bool,
    #[arg(long, requires = "emit_binding_provenance")]
    compact_annotations: bool,
    #[arg(long, default_value = "default", value_parser = ["default", "compact"])]
    style: String,
    #[arg(long)]
    assume_standard_libraries: bool,
    #[arg(long, default_value = "luau", value_parser = ["lua", "luau"])]
    output_extension: String,
    #[arg(long)]
    export_manifest: Option<PathBuf>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 512, requires = "cache_dir")]
    cache_max_mib: u64,
    #[arg(long, conflicts_with = "cache_dir")]
    stats_json: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
struct ValidateArgs {
    src: PathBuf,
    out: PathBuf,
    #[arg(short = 'e', long)]
    encoded: bool,
    #[arg(short, long, default_value_t = 203)]
    key: u8,
    #[arg(short, long, default_value_t = 0)]
    threads: usize,
    #[arg(short, long)]
    verbose: bool,
    #[arg(long)]
    dont_reuse_var: bool,
    #[arg(long)]
    no_synth_helpers: bool,
    #[arg(long)]
    assume_no_nan: bool,
    #[arg(long)]
    synthesize_arithmetic_loops: bool,
    #[arg(long)]
    strict_no_synthetic_control: bool,
    #[arg(long, conflicts_with = "strict_no_synthetic_control")]
    allow_certified_dispatcher: bool,
    #[arg(long)]
    analyze: Option<PathBuf>,
    #[arg(long)]
    tool_dir: Option<PathBuf>,
    #[arg(long, default_value = "default", value_parser = ["default", "compact"])]
    style: String,
    #[arg(long, default_value = "new")]
    solver: String,
}

fn main() {
    luau_lifter::install_quiet_panic_hook();

    match std::env::args().nth(1).as_deref() {
        Some("decompile-folder") => match Cli::parse().command {
            Command::DecompileFolder(a) => {
                let key = if a.encoded { 203 } else { a.key };
                if let Some(path) = a.stats_json.clone() {
                    luau_lifter::stats::enable(path, String::new());
                }
                let options = luau_lifter::DecompileOptions {
                    dont_reuse_var: a.dont_reuse_var,
                    no_synth_helpers: a.no_synth_helpers,
                    assume_no_nan: a.assume_no_nan,
                    synthesize_arithmetic_loops: a.synthesize_arithmetic_loops,
                    emit_binding_provenance: a.emit_binding_provenance,
                    compact_annotations: a.compact_annotations,
                    compact_style: a.style == "compact",
                    assume_standard_libraries: a.assume_standard_libraries,
                    control_flow_policy: folder_control_flow_policy(
                        a.strict_no_synthetic_control,
                        a.allow_certified_dispatcher,
                    ),
                    ..luau_lifter::DecompileOptions::default()
                };
                let code = batch::run_with_cache(
                    &a.src,
                    &a.out,
                    key,
                    a.threads,
                    a.verbose,
                    options,
                    a.emit_upvalue_analysis || a.emit_binding_provenance,
                    &a.output_extension,
                    a.export_manifest.as_deref(),
                    a.cache_dir.as_deref(),
                    a.cache_max_mib,
                );
                finish(code);
            }
            _ => unreachable!("argv[1] dispatch guarantees the DecompileFolder variant"),
        },
        Some("validate-folder") => match Cli::parse().command {
            Command::ValidateFolder(a) => {
                let key = if a.encoded { 203 } else { a.key };
                let old_solver = match a.solver.as_str() {
                    "old" => true,
                    "new" => false,
                    other => {
                        eprintln!("error: --solver must be 'new' or 'old', got '{other}'");
                        finish(2);
                    }
                };
                let code = validate::run(
                    &a.src,
                    &a.out,
                    key,
                    a.threads,
                    a.verbose,
                    luau_lifter::DecompileOptions {
                        dont_reuse_var: a.dont_reuse_var,
                        no_synth_helpers: a.no_synth_helpers,
                        assume_no_nan: a.assume_no_nan,
                    synthesize_arithmetic_loops: a.synthesize_arithmetic_loops,
                        compact_style: a.style == "compact",
                        control_flow_policy: folder_control_flow_policy(
                            a.strict_no_synthetic_control,
                            a.allow_certified_dispatcher,
                        ),
                        ..luau_lifter::DecompileOptions::default()
                    },
                    a.analyze.as_deref(),
                    a.tool_dir.as_deref(),
                    old_solver,
                );
                finish(code);
            }
            _ => unreachable!("argv[1] dispatch guarantees the ValidateFolder variant"),
        },
        Some("--help") | Some("-h") | Some("--version") | Some("-V") => {
            Cli::parse();
        }
        _ => {
            luau_lifter::with_decompile_stack(run_single_file);
        }
    }
}

fn folder_control_flow_policy(
    strict_requested: bool,
    allow_requested: bool,
) -> luau_lifter::ControlFlowOutputPolicy {
    if allow_requested && !strict_requested {
        luau_lifter::ControlFlowOutputPolicy::AllowCertifiedDispatcher
    } else {
        luau_lifter::ControlFlowOutputPolicy::StrictNoSyntheticControl
    }
}

#[cfg(test)]
mod policy_tests {
    use super::{Cli, Command, folder_control_flow_policy};
    use clap::Parser;
    use luau_lifter::ControlFlowOutputPolicy;

    #[test]
    fn loop_synthesis_is_explicit_in_folder_and_validation_cli() {
        for command in ["decompile-folder", "validate-folder"] {
            for enabled in [false, true] {
                let mut argv = vec!["luau-lifter", command, "src", "out"];
                if enabled {
                    argv.push("--synthesize-arithmetic-loops");
                }
                let parsed = Cli::try_parse_from(argv).unwrap();
                let actual = match parsed.command {
                    Command::DecompileFolder(args) => args.synthesize_arithmetic_loops,
                    Command::ValidateFolder(args) => args.synthesize_arithmetic_loops,
                };
                assert_eq!(actual, enabled);
            }
        }
    }

    #[test]
    fn ordinary_folder_defaults_to_strict_no_synthetic_control() {
        assert_eq!(
            folder_control_flow_policy(false, false),
            ControlFlowOutputPolicy::StrictNoSyntheticControl
        );
        assert_eq!(
            folder_control_flow_policy(true, false),
            ControlFlowOutputPolicy::StrictNoSyntheticControl
        );
    }

    #[test]
    fn dispatcher_requires_explicit_diagnostic_opt_in() {
        assert_eq!(
            folder_control_flow_policy(false, true),
            ControlFlowOutputPolicy::AllowCertifiedDispatcher
        );
    }

    #[test]
    fn cli_preserves_strict_flag_and_rejects_conflicting_allow() {
        let parsed = Cli::try_parse_from([
            "luau-lifter",
            "decompile-folder",
            "src",
            "out",
            "--strict-no-synthetic-control",
        ])
        .expect("legacy strict flag remains accepted");
        let Command::DecompileFolder(args) = parsed.command else {
            panic!("expected folder command");
        };
        assert!(args.strict_no_synthetic_control);
        assert!(!args.allow_certified_dispatcher);

        assert!(
            Cli::try_parse_from([
                "luau-lifter",
                "decompile-folder",
                "src",
                "out",
                "--strict-no-synthetic-control",
                "--allow-certified-dispatcher",
            ])
            .is_err()
        );
    }
}

const SINGLE_FILE_USAGE: &str = "usage: luau-lifter <bytecode file> [-e] [-o PATH] [--threads N] [--script-name NAME] \
[--stats-json PATH] [--style default|compact] [--strict-no-synthetic-control] \
[--allow-certified-dispatcher] [--dont-reuse-var] [--no-synth-helpers] [--no-deinline] [--assume-no-nan] \
[--assume-standard-libraries] [--synthesize-arithmetic-loops]\n       luau-lifter --help";

fn usage_error(message: &str) -> ! {
    eprintln!("error: {message}\n{SINGLE_FILE_USAGE}");
    std::process::exit(2);
}

fn run_single_file() {
    let mut args = std::env::args().skip(1);
    let Some(file_name) = args.next() else { usage_error("expected a bytecode file") };
    let mut key = 1;
    let mut encoded = false;
    let mut out_path: Option<PathBuf> = None;
    let mut threads: usize = 0;
    let mut script_name: Option<String> = None;
    let mut stats_json = None;
    let mut options = luau_lifter::DecompileOptions::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-e" => {
                key = 203;
                encoded = true;
            }
            "-o" | "--output" => {
                out_path = Some(PathBuf::from(args.next().unwrap_or_else(|| usage_error("-o/--output requires a path"))));
            }
            "-t" | "--threads" => {
                let raw = args.next().unwrap_or_else(|| usage_error("--threads requires a number"));
                threads = raw.parse::<usize>().unwrap_or_else(|_| usage_error(&format!("invalid --threads value: {raw}")));
            }
            "--dont-reuse-var" => options.dont_reuse_var = true,
            "--no-synth-helpers" => options.no_synth_helpers = true,
            "--no-deinline" => options.no_deinline = true,
            "--assume-no-nan" => options.assume_no_nan = true,
            "--assume-standard-libraries" => options.assume_standard_libraries = true,
            "--synthesize-arithmetic-loops" => options.synthesize_arithmetic_loops = true,
            "--allow-certified-dispatcher" => {
                options.control_flow_policy =
                    luau_lifter::ControlFlowOutputPolicy::AllowCertifiedDispatcher;
            }
            "--strict-no-synthetic-control" => {
                options.control_flow_policy =
                    luau_lifter::ControlFlowOutputPolicy::StrictNoSyntheticControl;
            }
            "--script-name" => {
                script_name = Some(args.next().unwrap_or_else(|| usage_error("--script-name requires a value")));
            }
            "--stats-json" => {
                stats_json = Some(PathBuf::from(args.next().unwrap_or_else(|| usage_error("--stats-json requires a path"))));
            }
            "--style" | "--style=default" | "--style=compact" => {
                let style = match arg.strip_prefix("--style=") {
                    Some(style) => style.to_owned(),
                    None => args.next().unwrap_or_else(|| usage_error("--style requires `default` or `compact`")),
                };
                options.compact_style = match style.as_str() {
                    "compact" => true,
                    "default" => false,
                    other => usage_error(&format!("--style must be `default` or `compact`, got `{other}`")),
                };
            }
            _ => usage_error(&format!("unexpected argument: {arg}")),
        }
    }

    let pool_threads = if threads > 0 {
        threads
    } else {
        let size = std::fs::metadata(&file_name).map_or(0, |file| file.len());
        if size < 16 << 10 {
            1
        } else {
            std::thread::available_parallelism().map_or(8, |n| n.get().min(16))
        }
    };
    let _ = luau_lifter::configure_thread_pool(pool_threads);
    if let Some(path) = stats_json {
        luau_lifter::stats::enable(path, file_name.clone());
    }
    let bytecode = std::fs::read(&file_name).unwrap_or_else(|error| {
        eprintln!("error: cannot read {file_name}: {error}");
        std::process::exit(2);
    });
    let mut result =
        luau_lifter::try_decompile_bytecode_with_options(&bytecode, key, script_name.as_deref(), options);
    if !encoded
        && let Err(error) = &result
        && error.starts_with("deserialize:")
        && let Ok(source) =
            luau_lifter::try_decompile_bytecode_with_options(&bytecode, 203, script_name.as_deref(), options)
    {
        result = Ok(source);
    }
    match result {
        Ok(source) => {
            if let Some(path) = out_path {
                if let Err(error) = std::fs::write(&path, source.as_bytes()) {
                    eprintln!("error: cannot write {}: {error}", path.display());
                    finish(2);
                }
            } else {
                println!("{source}");
            }
        }
        Err(err) => {
            eprintln!("{err}");
            finish(1);
        }
    }
    finish(0);
}

fn finish(code: i32) -> ! {
    if let Err(error) = luau_lifter::profile::write_json() {
        eprintln!("write pass profile: {error}");
        std::process::exit(if code == 0 { 2 } else { code });
    }
    if let Err(error) = luau_lifter::stats::write_json() {
        eprintln!("write stats: {error}");
        std::process::exit(if code == 0 { 2 } else { code });
    }
    std::process::exit(code);
}
