const BYTECODE: &[u8] = include_bytes!("fixtures/return_guard.luaubc");

fn decompile() -> String {
    luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles")
}

#[test]
fn guard_return_is_not_fused_into_and_or() {
    let source = decompile();
    assert!(!source.contains(" and 1 or "), "{source}");
    assert!(source.contains("\t\treturn 1\n\tend\n"), "{source}");
    assert!(source.contains("\treturn 1 + math.clamp("), "{source}");
}

#[test]
fn boolean_returns_fold_only_on_a_boolean_condition() {
    let source = decompile();
    assert!(!source.contains("and true or false"), "{source}");
    assert!(source.contains("return if callback(p) then true else false"), "{source}");
    assert!(!source.contains("return callback(p)\n"), "truthy values must still become booleans: {source}");
    assert!(source.contains("\tif p < 1 then\n\t\treturn true\n\tend\n\n\treturn false\n"), "{source}");
}
