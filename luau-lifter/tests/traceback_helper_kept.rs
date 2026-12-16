use luau_lifter::{DecompileOptions, try_decompile_bytecode_artifact_with_diagnostics};

const BYTECODE: &[u8] = include_bytes!("fixtures/traceback_helper.luaubc");

#[test]
fn copies_of_a_tracing_helper_stay_written_out() {
    let source = try_decompile_bytecode_artifact_with_diagnostics(BYTECODE, 1, None, DecompileOptions::default())
        .expect("decompiles")
        .source;
    assert!(source.contains("debug.traceback"), "{source}");
    assert!(!source.contains("inferred equivalent call"), "{source}");
}

#[test]
fn a_frame_scan_blaming_within_a_branch_keeps_calls_rebuilt() {
    const SCAN: &[u8] = include_bytes!("fixtures/frame_scan_blame.luaubc");
    let source = try_decompile_bytecode_artifact_with_diagnostics(SCAN, 1, None, DecompileOptions::default())
        .expect("decompiles")
        .source;
    assert!(source.contains("scale(p, 2) + scale(p2, 3)"), "{source}");
}
