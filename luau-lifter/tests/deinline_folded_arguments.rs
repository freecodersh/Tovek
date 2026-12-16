//! Copies whose constant arguments Luau folded into text, operands and
//! defaults, function literals as arguments, and several copies in one
//! statement.
//!
//! The accompanying source was compiled with Luau c2ec0d4:
//! `luau-compile --binary -O2 -g1 deinline_folded_arguments.luau`.

const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_folded_arguments.luaubc");

#[test]
fn folded_arguments_are_passed_again() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    for call in [
        "test(\"adds\", function()",
        "test(\"100%\", function()",
        "near(data.x, 2)",
        "near(data.y, 2, 0.5)",
        "connect(data, nil, false)",
        "connect(data, 443, true)",
        "store(\"7\")",
        "data.use(tag(\"a\"), tag(\"b\"))",
    ] {
        assert!(source.contains(call), "{call}\n{source}");
    }
}

#[test]
fn an_optional_flag_left_out_is_left_out_again() {
    const FLAG: &[u8] = include_bytes!("fixtures/deinline_optional_flag.luaubc");
    let source = luau_lifter::try_decompile_bytecode_with_options(FLAG, 1, None, Default::default())
        .expect("fixture decompiles");
    for call in ["checkArgs(\"t\", \"table\", list) --", "checkArgs(\"n\", \"number\", value, true)"] {
        assert!(source.contains(call), "{call}\n{source}");
    }
    assert_eq!(source.matches("error(").count(), 1, "{source}");
}
