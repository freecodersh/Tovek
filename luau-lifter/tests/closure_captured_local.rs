const BYTECODE: &[u8] = include_bytes!("fixtures/closure_captured_nil_init.luaubc");

#[test]
fn closure_captured_nil_init_is_one_variable() {
    let out = luau_lifter::decompile_bytecode(BYTECODE, 1);

    assert!(
        !out.contains("local _ ="),
        "regressed: reader-less captured write collapsed to `local _ =`\n{out}"
    );

    assert!(
        out.contains("\tinputEndedConnection = "),
        "missing plain assignment for inputEndedConnection:\n{out}"
    );
    assert!(
        out.contains("\tinputChangedConnection = "),
        "missing plain assignment for inputChangedConnection:\n{out}"
    );
    assert!(
        out.contains("inputEndedConnection:Disconnect()") && out.contains("inputChangedConnection:Disconnect()"),
        "closures must reference the assigned connections, not dead nil locals:\n{out}"
    );

    assert!(
        !out.contains("v:Disconnect()") && !out.contains("v2:Disconnect()"),
        "a closure still disconnects a dead nil local:\n{out}"
    );
}
