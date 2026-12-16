use luau_lifter::{DecompileOptions, try_decompile_bytecode_artifact_with_diagnostics};

const BYTECODE: &[u8] = include_bytes!("fixtures/fresh_closure_o1_without_dupclosure.luaubc");

#[test]
fn the_fresh_literal_captures_a_written_local() {
    let artifact =
        try_decompile_bytecode_artifact_with_diagnostics(BYTECODE, 1, None, DecompileOptions::default())
            .expect("decompiles");
    let source = &artifact.source;
    let assigned = source.lines().find_map(|line| {
        let (left, right) = line.trim().split_once(" = ")?;
        (right == "print" && !left.starts_with("local ")).then_some(left)
    });
    let assigned = assigned.unwrap_or_else(|| panic!("no split declaration of the captured local:\n{source}"));
    assert!(source.contains(&format!("local {assigned}\n")), "{source}");
    assert!(source.contains(&format!("\t\t{assigned}(p)")), "{source}");
}
