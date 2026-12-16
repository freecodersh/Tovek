const BYTECODE: &[u8] = include_bytes!("fixtures/shared_return_tail.luaubc");

#[test]
fn shared_return_is_emitted_once_after_the_nested_conditional() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    let first_person = &source[source.find("firstPersonOffset").unwrap()..source.find("nameOf").unwrap()];
    assert_eq!(first_person.matches("return callback()").count(), 1, "{source}");
    assert!(first_person.contains("if instance and instance.Parent then"), "{source}");
    assert!(!first_person.contains("else"), "{source}");
}
