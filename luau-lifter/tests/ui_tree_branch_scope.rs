const BYTECODE: &[u8] = include_bytes!("fixtures/ui_tree_branch_scope.luaubc");

#[test]
fn a_tree_rebuilds_around_a_scope_settled_before_its_capture() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains(":New(\"Frame\")({"), "{source}");
    let children = source.find("[Children] = {").expect("children field");
    let first = source[children..].trim_start_matches("[Children] = {").trim_start();
    assert!(first.starts_with("scope:New(\"UIScale\")"), "{source}");
}
