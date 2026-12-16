//! §2.8 OOP method-colon recovery + `self`.
//!
//! `function T:method(...)` is exact Lua sugar for `function T.method(self, ...)`.
//! On real decompiler output the implicit receiver survives as an ordinary first
//! parameter named `p`/`pN` (never `self`), so the formatter — which only renders
//! colon-form when param[0] is literally named `"self"` (path-1,
//! formatter.rs:1255) or is wholly unused with a matching call site (path-2) —
//! keeps the dot-form for the common OOP idiom `function T.method(p) ... p.field
//! / p:siblingMethod() ...`.
//!
//! This pass detects genuine *method definitions* (an assignment of a closure to
//! `Prefix.name`) whose first parameter is genuinely the receiver, and renames
//! that parameter's [`RcLocal`] to `Some("self")`. Because `RcLocal` identity is
//! id-based (the same `Arc` is shared at every body occurrence) the rename shows
//! everywhere the parameter is used, and the formatter's path-1 then emits
//! `function T:method()` with the body reading `self.field`.
//!
//! Renaming the definition to colon-form is ALWAYS runtime-safe: it only declares
//! the existing first parameter as the implicit `self`. Call sites are rendered
//! from separate AST nodes and are untouched — a dot-call `T.method(obj, x)` and
//! a colon-call `obj:method(x)` both still bind `obj` to `self`; no argument is
//! added or dropped. The gate below exists purely for *fidelity* (don't convert a
//! plain static utility whose first arg merely happens to be indexed), never for
//! correctness.
//!
//! ## Gate (convert iff `base` holds AND at least one receiver signal fires)
//!
//! `base` (all required — B2/B3 are load-bearing: violating them makes the
//! formatter silently emit invalid `function T.method(self, self)` / shadowed
//! `self`):
//!   * **B1** param[0] is never reassigned in the body.
//!   * **B2** no *other* parameter is already named `"self"`.
//!   * **B3** the body mentions no local/global named `"self"`.
//!
//! receiver signals (>= 1 required):
//!   * **sibling_a** param[0] is the receiver of `p0:X(...)` where `X` is a method
//!     defined on the SAME prefix elsewhere in the script (a true
//!     `self:otherMethod()` self-call). Raw `p0:anyMethod()` is BANNED — 55/57 of
//!     its false positives are static utils calling Roblox-API methods like
//!     `npcModel:FindFirstChild`.
//!   * **b** param[0] is the base of an assignment-LHS index (`p0.field = ..` /
//!     `p0[k] = ..`).
//!   * **c** param[0] is the base of an index whose key is an underscore-prefixed
//!     identifier (`p0._private`), read or written.
//!   * **d** the method name occurs anywhere in the script as a colon-call
//!     `<expr>:method(`, UNLESS the same name also appears as a static dot-call
//!     `Prefix.method(arg, ..)` (shaves the `Create`-vs-`TweenService:Create`
//!     collision).
//!
//! A closure field of a table constructor (`return { m = function(p0) ... }`,
//! which the module is still written as when this runs) is a method of that
//! table, its other closure fields the siblings. Props and handler tables also
//! hold closures under string keys, so there only the strong signals count:
//! `sibling_a` and `d`.
//!
//! ## Classes
//!
//! What a definition's own body and the calls do not tell, its class can
//! ([`Class`]): a component's definitions are methods, and so are those of a
//! metatable that use a field its methods or constructor do, or do not use
//! their first parameter although there are methods.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{Block, Index, LValue, Literal, LocalRw, RValue, RcLocal, Select, Statement, Traverse};

fn local_ptr(local: &RcLocal) -> usize {
    &*local.0 .0 as *const _ as usize
}

fn is_valid_name(name: &[u8]) -> bool {
    if name.is_empty() {
        return false;
    }
    if !name
        .iter()
        .enumerate()
        .all(|(i, &c)| (i != 0 && c.is_ascii_digit()) || c.is_ascii_alphabetic() || c == b'_')
    {
        return false;
    }
    const RESERVED_KEYWORDS: &[&str] = &[
        "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "if", "in",
        "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
    ];
    let name_str = std::str::from_utf8(name).unwrap_or("");
    !RESERVED_KEYWORDS.contains(&name_str)
}

fn is_valid_named_function_prefix(value: &RValue) -> bool {
    match value {
        RValue::Global(_) | RValue::Local(_) => true,
        RValue::Index(index) => {
            matches!(
                index.right.as_ref(),
                RValue::Literal(Literal::String(key)) if is_valid_name(key)
            ) && is_valid_named_function_prefix(&index.left)
        }
        _ => false,
    }
}

fn method_target(name: &LValue) -> Option<(&RValue, &str)> {
    let LValue::Index(index) = name else {
        return None;
    };
    let RValue::Literal(Literal::String(method)) = index.right.as_ref() else {
        return None;
    };
    if !is_valid_name(method) || !is_valid_named_function_prefix(&index.left) {
        return None;
    }
    Some((&index.left, std::str::from_utf8(method).ok()?))
}

#[derive(Default)]
struct ScriptScan {
    sibling_defs: FxHashMap<String, Vec<RValue>>,
    colon_call_methods: FxHashSet<Vec<u8>>,
    static_dot_call_methods: FxHashSet<Vec<u8>>,
    definitions: Vec<Definition>,
    metatables: Vec<RValue>,
    components: Vec<RValue>,
}

struct Definition {
    owner: Owner,
    method: String,
    function: by_address::ByAddress<triomphe::Arc<parking_lot::Mutex<crate::Function>>>,
}

/// Entry point. Scan the whole tree for module-level facts and method
/// definitions, then convert each genuine definition in place.
pub fn recover_methods(block: &mut Block) {
    let mut scan = ScriptScan::default();
    scan_block(block, true, &mut scan);
    for definition in &scan.definitions {
        try_convert_method(definition, |function, p0| is_receiver(definition, function, p0, &scan));
    }
    for class in Class::of(&scan) {
        for definition in class.definitions(&scan) {
            try_convert_method(definition, |function, p0| class.is_receiver(&definition.method, function, p0));
        }
    }
}

fn scan_block(block: &Block, called: bool, scan: &mut ScriptScan) {
    for statement in block.iter() {
        scan_statement(statement, called, scan);
    }
}

fn scan_statement(statement: &Statement, called: bool, scan: &mut ScriptScan) {
    if let Statement::Assign(assign) = statement
        && let ([left], [RValue::Closure(closure)]) = (assign.left.as_slice(), assign.right.as_slice())
        && let Some((prefix, method)) = method_target(left)
    {
        if called {
            let bucket = scan.sibling_defs.entry(method.to_string()).or_default();
            if !bucket.contains(prefix) {
                bucket.push(prefix.clone());
            }
        }
        scan.define(Owner::Prefix(prefix.clone()), method, closure);
    }
    if let Statement::Assign(assign) = statement
        && let ([left], [right]) = (assign.left.as_slice(), assign.right.as_slice())
    {
        match (left, right) {
            (LValue::Index(index), RValue::Local(_) | RValue::Index(_)) if *index.left == *right
                && matches!(index.right.as_ref(), RValue::Literal(Literal::String(key)) if key == b"__index") => scan.note_metatable(right),
            (LValue::Local(local), RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call))) if call.method == "extend" =>
                scan.components.push(local.clone().into()),
            _ => {}
        }
    }

    if let Statement::MethodCall(method_call) = statement {
        scan.note_colon_call(method_call, called);
    }

    if let Statement::Call(call) = statement {
        note_static_dot_call(call, called, scan);
    }

    statement.visit_rvalues(&mut |rvalue| {
        scan_rvalue(rvalue, called, scan);
        true
    });
    if let Statement::Assign(assign) = statement {
        for left in &assign.left {
            left.traverse_rvalues_ref(&mut |value| if let RValue::Closure(closure) = value {
                scan_block(&closure.function.lock().body, false, scan);
            });
        }
    }

    for_each_child_block(statement, |child| scan_block(child, called, scan));
}

fn scan_rvalue(rvalue: &RValue, called: bool, scan: &mut ScriptScan) {
    match rvalue {
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
            scan.note_colon_call(method_call, called);
        }
        RValue::Call(call) | RValue::Select(Select::Call(call)) => {
            note_static_dot_call(call, called, scan);
        }
        RValue::Table(table) => define_table_methods(table, scan),
        RValue::Closure(closure) => scan_block(&closure.function.lock().body, called, scan),
        _ => {}
    }

    rvalue.visit_rvalues(&mut |child| {
        scan_rvalue(child, called, scan);
        true
    });
}

impl ScriptScan {
    fn define(&mut self, owner: Owner, method: &str, closure: &crate::Closure) {
        self.definitions.push(Definition { owner, method: method.to_string(), function: closure.function.clone() });
    }

    fn note_metatable(&mut self, table: &RValue) {
        if is_valid_named_function_prefix(table) && !self.metatables.contains(table) {
            self.metatables.push(table.clone());
        }
    }

    fn note_colon_call(&mut self, call: &crate::MethodCall, called: bool) {
        if called && !self.colon_call_methods.contains(call.method.as_bytes()) {
            self.colon_call_methods.insert(call.method.clone().into());
        }
    }
}

fn note_static_dot_call(call: &crate::Call, called: bool, scan: &mut ScriptScan) {
    if let Some((_, table)) = set_metatable(call) {
        scan.note_metatable(table);
    }
    if called
        && let RValue::Index(index) = call.value.as_ref()
        && let RValue::Literal(Literal::String(method)) = index.right.as_ref()
        && !scan.static_dot_call_methods.contains(method.as_slice())
        && is_valid_name(method)
    {
        scan.static_dot_call_methods.insert(method.clone());
    }
}

enum Owner {
    Prefix(RValue),
    Fields(std::rc::Rc<FxHashSet<String>>),
}

fn define_table_methods(table: &crate::Table, scan: &mut ScriptScan) {
    fn field_method<'a>(key: &'a Option<RValue>, value: &RValue) -> Option<&'a str> {
        match (key, value) {
            (Some(RValue::Literal(Literal::String(name))), RValue::Closure(_)) if is_valid_name(name) => {
                std::str::from_utf8(name).ok()
            }
            _ => None,
        }
    }
    let mut siblings = None;
    for (key, value) in &table.0 {
        if let (Some(method), RValue::Closure(closure)) = (field_method(key, value), value) {
            let siblings = siblings.get_or_insert_with(|| std::rc::Rc::new(table.0.iter()
                .filter_map(|(key, value)| field_method(key, value).map(str::to_string)).collect::<FxHashSet<_>>()));
            scan.define(Owner::Fields(siblings.clone()), method, closure);
        }
    }
}

fn set_metatable(call: &crate::Call) -> Option<(&RValue, &RValue)> {
    match (call.value.as_ref(), call.arguments.as_slice()) {
        (RValue::Global(global), [object, table]) if global.0 == b"setmetatable" => Some((object, table)),
        _ => None,
    }
}

struct Class<'a> {
    prefix: &'a RValue,
    component: bool,
    has_methods: bool,
    fields: FxHashSet<Vec<u8>>,
}

impl<'a> Class<'a> {
    fn of(scan: &'a ScriptScan) -> Vec<Self> {
        let prefixes = scan.components.iter().chain(scan.metatables.iter().filter(|table| !scan.components.contains(table)));
        prefixes.enumerate().map(|(index, prefix)| {
            let mut class = Self { prefix, component: index < scan.components.len(), has_methods: false, fields: FxHashSet::default() };
            for definition in class.definitions(scan) {
                let function = definition.function.lock();
                match function.parameters.first() {
                    Some(receiver) if receiver.0.0.lock().0.as_deref() == Some("self") => {
                        class.has_methods = true;
                        note_fields(&function.body, &|local| local == receiver, &mut class.fields);
                    }
                    _ if is_constructor(&definition.method) => {
                        let mut objects = FxHashSet::default();
                        note_objects(&function.body, &mut objects, &mut class.fields);
                        note_fields(&function.body, &|local| objects.contains(local), &mut class.fields);
                    }
                    _ => {}
                }
            }
            class
        }).collect()
    }

    fn definitions(&self, scan: &'a ScriptScan) -> impl Iterator<Item = &'a Definition> + use<'a> {
        let prefix = self.prefix;
        scan.definitions.iter().filter(move |definition| matches!(&definition.owner, Owner::Prefix(owner) if owner == prefix))
    }

    fn is_receiver(&self, method: &str, function: &crate::Function, p0: &RcLocal) -> bool {
        if method.starts_with("__") || is_constructor(method) {
            return false;
        }
        if self.component {
            return !matches!(method, "getDerivedStateFromProps" | "validateProps");
        }
        if ["is", "from"].iter().any(|prefix| method.strip_prefix(prefix)
            .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_lowercase()))) {
            return false;
        }
        let mut fields = FxHashSet::default();
        note_fields(&function.body, &|local| local == p0, &mut fields);
        fields.iter().any(|field| self.fields.contains(field))
            || self.has_methods && !any_statement(&function.body, &mut |statement| !statement.visit_local_reads(&mut |local| local != p0))
    }
}

fn is_constructor(method: &str) -> bool {
    matches!(method, "new" | "New" | "create" | "Create")
}

fn any_statement(block: &Block, test: &mut dyn FnMut(&Statement) -> bool) -> bool {
    block.any_statement(&mut |statement| {
        let mut found = test(statement);
        crate::functions::closures(statement, &mut |closure| found = found || any_statement(&closure.function.lock().body, test));
        found
    })
}

fn note_fields(block: &Block, object: &dyn Fn(&RcLocal) -> bool, fields: &mut FxHashSet<Vec<u8>>) {
    let mut note = |index: &Index| {
        if let (RValue::Local(local), RValue::Literal(Literal::String(key))) = (index.left.as_ref(), index.right.as_ref())
            && object(local)
        {
            fields.insert(key.clone());
        }
    };
    any_statement(block, &mut |statement| {
        if let Statement::Assign(assign) = statement {
            assign.left.iter().filter_map(LValue::as_index).for_each(&mut note);
        }
        crate::functions::values(statement, &mut |value| if let RValue::Index(index) = value { note(index) });
        false
    });
}

fn note_objects(block: &Block, objects: &mut FxHashSet<RcLocal>, fields: &mut FxHashSet<Vec<u8>>) {
    fn note(value: &RValue, objects: &mut FxHashSet<RcLocal>, fields: &mut FxHashSet<Vec<u8>>) {
        match value {
            RValue::Local(local) => { objects.insert(local.clone()); }
            RValue::Table(table) => fields.extend(table.0.iter().filter_map(|(key, _)| match key {
                Some(RValue::Literal(Literal::String(key))) => Some(key.clone()),
                _ => None,
            })),
            _ => {}
        }
    }
    any_statement(block, &mut |statement| {
        let mut made = false;
        if let Statement::Call(call) = statement && let Some((object, _)) = set_metatable(call) {
            note(object, objects, fields);
        }
        crate::functions::values(statement, &mut |value| {
            if let RValue::Call(call) | RValue::Select(Select::Call(call)) = value && let Some((object, _)) = set_metatable(call) {
                made = true;
                note(object, objects, fields);
            }
        });
        if made && let Statement::Assign(assign) = statement && let [LValue::Local(local)] = assign.left.as_slice() {
            objects.insert(local.clone());
        }
        false
    });
}

fn try_convert_method(definition: &Definition, is_receiver: impl FnOnce(&crate::Function, &RcLocal) -> bool) {
    let function = definition.function.lock();
    let Some(p0) = function.parameters.first() else {
        return;
    };
    if p0.0.lock().source_name().is_some_and(|name| name != "self") {
        return;
    }

    if p0.0 .0.lock().0.as_deref() == Some("self") {
        return;
    }

    let p0_key = local_ptr(p0);

    if function
        .parameters
        .iter()
        .skip(1)
        .any(|param| param.0 .0.lock().0.as_deref() == Some("self"))
    {
        return;
    }

    if !is_receiver(&function, p0) {
        return;
    }

    if block_mentions_self_name(&function.body) {
        return;
    }
    if block_shadows_p0_with_self(&function.body, p0_key) {
        return;
    }
    if block_writes_local(&function.body, p0_key) {
        return;
    }

    p0.0 .0.lock().0 = Some("self".into());
}

fn is_receiver(Definition { owner, method, .. }: &Definition, function: &crate::Function, p0: &RcLocal, scan: &ScriptScan) -> bool {
    if scan.colon_call_methods.contains(method.as_bytes()) && !scan.static_dot_call_methods.contains(method.as_bytes()) {
        return true;
    }
    let mut signals = ReceiverSignals::default();
    gather_receiver_signals(&function.body, owner, local_ptr(p0), scan, &mut signals);
    signals.sibling_a || matches!(owner, Owner::Prefix(_)) && (signals.assign_lhs_index || signals.underscore_field)
}

#[derive(Default)]
struct ReceiverSignals {
    sibling_a: bool,
    assign_lhs_index: bool,
    underscore_field: bool,
}

fn gather_receiver_signals(
    block: &Block,
    owner: &Owner,
    p0_key: usize,
    scan: &ScriptScan,
    out: &mut ReceiverSignals,
) {
    for statement in block.iter() {
        if let Statement::Assign(assign) = statement {
            for lvalue in &assign.left {
                if let LValue::Index(index) = lvalue {
                    if rvalue_is_local(&index.left, p0_key) {
                        out.assign_lhs_index = true;
                        if index_key_is_underscore(index) {
                            out.underscore_field = true;
                        }
                    }
                    gather_signals_in_rvalue(&index.left, owner, p0_key, scan, out);
                    gather_signals_in_rvalue(&index.right, owner, p0_key, scan, out);
                }
            }
        }

        if let Statement::MethodCall(method_call) = statement {
            check_sibling_call(method_call, owner, p0_key, scan, out);
        }

        statement.visit_rvalues(&mut |rvalue| {
            gather_signals_in_rvalue(rvalue, owner, p0_key, scan, out);
            true
        });

        for_each_child_block(statement, |child| {
            gather_receiver_signals(child, owner, p0_key, scan, out)
        });
    }
}

fn gather_signals_in_rvalue(
    rvalue: &RValue,
    owner: &Owner,
    p0_key: usize,
    scan: &ScriptScan,
    out: &mut ReceiverSignals,
) {
    match rvalue {
        RValue::Index(index) => {
            if rvalue_is_local(&index.left, p0_key) && index_key_is_underscore(index) {
                out.underscore_field = true;
            }
        }
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
            check_sibling_call(method_call, owner, p0_key, scan, out);
        }
        RValue::Closure(closure) => {
            gather_receiver_signals(
                &closure.function.lock().body,
                owner,
                p0_key,
                scan,
                out,
            );
        }
        _ => {}
    }

    rvalue.visit_rvalues(&mut |child| {
        gather_signals_in_rvalue(child, owner, p0_key, scan, out);
        true
    });
}

fn check_sibling_call(
    method_call: &crate::MethodCall,
    owner: &Owner,
    p0_key: usize,
    scan: &ScriptScan,
    out: &mut ReceiverSignals,
) {
    let sibling = match owner {
        Owner::Prefix(prefix) => scan
            .sibling_defs
            .get(&method_call.method)
            .is_some_and(|prefixes| prefixes.iter().any(|p| p == prefix)),
        Owner::Fields(fields) => fields.contains(&method_call.method),
    };
    if sibling && rvalue_is_local(&method_call.value, p0_key) {
        out.sibling_a = true;
    }
}

fn rvalue_is_local(rvalue: &RValue, key: usize) -> bool {
    matches!(rvalue, RValue::Local(local) if local_ptr(local) == key)
}

fn index_key_is_underscore(index: &Index) -> bool {
    matches!(
        index.right.as_ref(),
        RValue::Literal(Literal::String(key))
            if key.first() == Some(&b'_') && is_valid_name(key)
    )
}

fn block_writes_local(block: &Block, key: usize) -> bool {
    block.iter().any(|s| statement_writes_local(s, key))
}

fn statement_writes_local(statement: &Statement, key: usize) -> bool {
    if !statement.visit_local_writes(&mut |w| local_ptr(w) != key)
    {
        return true;
    }
    if !statement.visit_rvalues(&mut |r| !rvalue_writes_local(r, key))
    {
        return true;
    }
    let mut found = false;
    for_each_child_block(statement, |child| {
        found = found || block_writes_local(child, key);
    });
    found
}

fn rvalue_writes_local(rvalue: &RValue, key: usize) -> bool {
    if let RValue::Closure(closure) = rvalue {
        if block_writes_local(&closure.function.lock().body, key) {
            return true;
        }
    }
    !rvalue.visit_rvalues(&mut |child| !rvalue_writes_local(child, key))
}

fn block_mentions_self_name(block: &Block) -> bool {
    block.iter().any(statement_mentions_self_name)
}

fn statement_mentions_self_name(statement: &Statement) -> bool {
    if !statement.visit_local_reads(&mut |local| !local_is_named_self(local))
        || !statement.visit_local_writes(&mut |local| !local_is_named_self(local))
    {
        return true;
    }
    if !statement.visit_rvalues(&mut |value| !rvalue_mentions_self_name(value))
    {
        return true;
    }
    if let Statement::Assign(assign) = statement {
        if assign.left.iter().any(lvalue_mentions_self_name) {
            return true;
        }
    }
    let mut found = false;
    for_each_child_block(statement, |child| {
        found = found || block_mentions_self_name(child);
    });
    found
}

fn lvalue_mentions_self_name(lvalue: &LValue) -> bool {
    match lvalue {
        LValue::Local(local) => local_is_named_self(local),
        LValue::Global(global) => global.0.as_slice() == b"self",
        LValue::Index(index) => {
            rvalue_mentions_self_name(&index.left) || rvalue_mentions_self_name(&index.right)
        }
    }
}

fn rvalue_mentions_self_name(rvalue: &RValue) -> bool {
    match rvalue {
        RValue::Local(local) => local_is_named_self(local),
        RValue::Global(global) => global.0.as_slice() == b"self",
        RValue::Closure(closure) => {
            let function = closure.function.lock();
            !function.parameters.iter().any(local_is_named_self)
                && block_mentions_self_name(&function.body)
        }
        _ => !rvalue.visit_rvalues(&mut |value| !rvalue_mentions_self_name(value)),
    }
}

fn local_is_named_self(local: &RcLocal) -> bool {
    local.0 .0.lock().0.as_deref() == Some("self")
}

fn block_uses_local(block: &Block, key: usize) -> bool {
    block.iter().any(|s| statement_uses_local(s, key))
}

fn statement_uses_local(statement: &Statement, key: usize) -> bool {
    if !statement.visit_local_reads(&mut |r| local_ptr(r) != key)
        || !statement.visit_local_writes(&mut |w| local_ptr(w) != key)
    {
        return true;
    }
    if !statement.visit_rvalues(&mut |r| !rvalue_uses_local(r, key)) {
        return true;
    }
    if let Statement::Assign(assign) = statement {
        if assign.left.iter().any(|lv| lvalue_uses_local(lv, key)) {
            return true;
        }
    }
    let mut found = false;
    for_each_child_block(statement, |child| {
        found = found || block_uses_local(child, key);
    });
    found
}

fn lvalue_uses_local(lvalue: &LValue, key: usize) -> bool {
    match lvalue {
        LValue::Local(local) => local_ptr(local) == key,
        LValue::Global(_) => false,
        LValue::Index(index) => {
            rvalue_uses_local(&index.left, key) || rvalue_uses_local(&index.right, key)
        }
    }
}

fn rvalue_uses_local(rvalue: &RValue, key: usize) -> bool {
    match rvalue {
        RValue::Local(local) => local_ptr(local) == key,
        RValue::Closure(closure) => block_uses_local(&closure.function.lock().body, key),
        _ => !rvalue.visit_rvalues(&mut |child| !rvalue_uses_local(child, key)),
    }
}

fn block_shadows_p0_with_self(block: &Block, p0_key: usize) -> bool {
    block.iter().any(|s| statement_shadows_p0_with_self(s, p0_key))
}

fn statement_shadows_p0_with_self(statement: &Statement, p0_key: usize) -> bool {
    if !statement.visit_rvalues(&mut |v| !rvalue_shadows_p0_with_self(v, p0_key)) {
        return true;
    }
    if let Statement::Assign(assign) = statement {
        if assign.left.iter().any(|lv| lvalue_shadows_p0_with_self(lv, p0_key)) {
            return true;
        }
    }
    let mut found = false;
    for_each_child_block(statement, |child| {
        found = found || block_shadows_p0_with_self(child, p0_key);
    });
    found
}

fn lvalue_shadows_p0_with_self(lvalue: &LValue, p0_key: usize) -> bool {
    match lvalue {
        LValue::Index(index) => {
            rvalue_shadows_p0_with_self(&index.left, p0_key)
                || rvalue_shadows_p0_with_self(&index.right, p0_key)
        }
        _ => false,
    }
}

fn rvalue_shadows_p0_with_self(rvalue: &RValue, p0_key: usize) -> bool {
    match rvalue {
        RValue::Closure(closure) => {
            let function = closure.function.lock();
            if function.parameters.iter().any(local_is_named_self) {
                block_uses_local(&function.body, p0_key)
            } else {
                block_shadows_p0_with_self(&function.body, p0_key)
            }
        }
        _ => !rvalue.visit_rvalues(&mut |child| !rvalue_shadows_p0_with_self(child, p0_key)),
    }
}

fn for_each_child_block(statement: &Statement, mut f: impl FnMut(&Block)) {
    match statement {
        Statement::If(r#if) => {
            f(&r#if.then_block.lock());
            f(&r#if.else_block.lock());
        }
        Statement::While(r#while) => f(&r#while.block.lock()),
        Statement::Repeat(repeat) => f(&repeat.block.lock()),
        Statement::NumericFor(numeric_for) => f(&numeric_for.block.lock()),
        Statement::GenericFor(generic_for) => f(&generic_for.block.lock()),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Assign, Block, Call, Closure, Function, Global, Index, LValue, Literal, Local, MethodCall,
        RValue, RcLocal, Return, Statement,
    };
    use by_address::ByAddress;
    use parking_lot::Mutex;
    use triomphe::Arc;

    fn local(name: &str) -> RcLocal {
        RcLocal::new(Local::new(Some(name.to_string())))
    }

    fn local_value(local: &RcLocal) -> RValue {
        RValue::Local(local.clone())
    }

    fn global(name: &str) -> RValue {
        RValue::Global(Global(name.as_bytes().to_vec()))
    }

    fn string(value: &str) -> RValue {
        RValue::Literal(Literal::String(value.as_bytes().to_vec()))
    }

    fn number(value: f64) -> RValue {
        RValue::Literal(Literal::Number(value))
    }

    fn method_assignment(
        prefix: RValue,
        method: &str,
        parameters: Vec<RcLocal>,
        body: Block,
    ) -> Statement {
        let function = Function {
            parameters,
            body,
            ..Default::default()
        };
        Assign::new(
            vec![LValue::Index(Index::new(prefix, string(method)))],
            vec![RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: Vec::new(),
            })],
        )
        .into()
    }

    fn method_call_stmt(receiver: RValue, method: &str, arguments: Vec<RValue>) -> Statement {
        MethodCall::new(receiver, method.to_string(), arguments).into()
    }

    fn first_param_name(block: &Block, index: usize) -> Option<String> {
        let Statement::Assign(assign) = &block.0[index] else {
            panic!("expected assign");
        };
        let RValue::Closure(closure) = &assign.right[0] else {
            panic!("expected closure");
        };
        let function = closure.function.lock();
        let name = function.parameters[0].0 .0.lock().0.clone();
        name
    }

    fn closure(parameters: Vec<RcLocal>, body: Block) -> RValue {
        RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function { parameters, body, ..Default::default() }))),
            upvalues: Vec::new(),
        })
    }

    fn first_param(value: &RValue) -> Option<String> {
        let RValue::Closure(closure) = value else { panic!("expected closure") };
        let name = closure.function.lock().parameters[0].0 .0.lock().0.clone();
        name
    }

    #[test]
    fn converts_table_constructor_fields_by_strong_signals_only() {
        let (remote, connect, changed) = (local("p"), local("p"), local("p"));
        let store = Assign::new(vec![LValue::Index(Index::new(local_value(&changed), string("Value")))], vec![number(1.0)]);
        let table = RValue::Table(crate::Table::new(vec![
            (Some(string("Remote")), closure(vec![remote], Block::default())),
            (Some(string("Connect")), closure(vec![connect.clone()], Block(vec![method_call_stmt(local_value(&connect), "Remote", vec![])]))),
            (Some(string("Changed")), closure(vec![changed], Block(vec![store.into()]))),
        ]));
        let mut block = Block(vec![Return::new(vec![table]).into()]);
        recover_methods(&mut block);
        let Statement::Return(ret) = &block.0[0] else { unreachable!() };
        let RValue::Table(table) = &ret.values[0] else { unreachable!() };
        let names: Vec<_> = table.0.iter().map(|(_, value)| first_param(value)).collect();
        assert_eq!(names, vec![Some("self".into()), Some("self".into()), Some("p".into())]);
    }

    #[test]
    fn a_class_tells_its_methods() {
        for class in [true, false] {
            let t = local("T");
            let object = local("object");
            let make = RValue::Call(Call::new(global("setmetatable"), vec![
                crate::Table::new(vec![(Some(string("kind")), number(1.0))]).into(), local_value(&t)]));
            let read = |field: &str| {
                let p = local("p");
                let body = Block(vec![Return::new(vec![Index::new(local_value(&p), string(field)).into()]).into()]);
                (p, body)
            };
            let mut body = vec![method_assignment(local_value(&t), "new", vec![local("p")], Block(vec![
                Assign::new(vec![object.clone().into()], vec![if class { make } else { number(1.0) }]).into(),
                Return::new(vec![object.into()]).into()]))];
            for (name, field) in [("describe", "kind"), ("convert", "other"), ("isKind", "kind")] {
                let (p, read) = read(field);
                body.push(method_assignment(local_value(&t), name, vec![p], read));
            }
            let stored = local("p");
            body.push(method_assignment(local_value(&t), "store", vec![stored.clone()], Block(vec![
                Assign::new(vec![LValue::Index(Index::new(local_value(&stored), string("kind")))], vec![number(2.0)]).into()])));
            body.push(method_assignment(local_value(&t), "reset", vec![local("p")], Block::default()));
            let mut block = Block(body);
            recover_methods(&mut block);
            let methods = (0..block.0.len()).filter(|&index| first_param_name(&block, index).as_deref() == Some("self")).collect::<Vec<_>>();
            assert_eq!(methods, if class { vec![1, 4, 5] } else { vec![4] });
        }
    }

    #[test]
    fn a_component_has_methods() {
        for base in ["extend", "other"] {
            let t = local("T");
            let mut block = Block(vec![
                Assign::new(vec![t.clone().into()], vec![MethodCall::new(global("Component"), base.to_string(), vec![string("T")]).into()]).into(),
                method_assignment(local_value(&t), "render", vec![local("p")], Block::default()),
                method_assignment(local_value(&t), "getDerivedStateFromProps", vec![local("p")], Block::default()),
            ]);
            recover_methods(&mut block);
            assert_eq!(first_param_name(&block, 1).as_deref() == Some("self"), base == "extend");
            assert_eq!(first_param_name(&block, 2).as_deref(), Some("p"));
        }
    }

    #[test]
    fn a_sibling_call_in_a_store_address_is_a_receiver_signal() {
        let t = global("T");
        let (p, f, p2) = (local("p"), local("f"), local("p"));
        let address = RValue::MethodCall(MethodCall::new(local_value(&p), "Remote".to_string(), vec![]));
        let store = Assign::new(vec![LValue::Index(Index::new(address, string("OnInvoke")))], vec![local_value(&f)]);
        let mut block = Block(vec![
            method_assignment(t.clone(), "Handle", vec![p, f], Block(vec![store.into()])),
            method_assignment(t, "Remote", vec![p2], Block::default()),
        ]);
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn converts_when_sibling_self_call() {
        let t = global("T");
        let p = local("p");
        let p2 = local("p");
        let block = Block(vec![
            method_assignment(
                t.clone(),
                "Update",
                vec![p.clone()],
                Block(vec![method_call_stmt(local_value(&p), "Helper", vec![])]),
            ),
            method_assignment(t.clone(), "Helper", vec![p2], Block::default()),
        ]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn converts_when_underscore_field_read() {
        let t = global("T");
        let p = local("p");
        let block = Block(vec![method_assignment(
            t,
            "Get",
            vec![p.clone()],
            Block(vec![Return::new(vec![RValue::Index(Index::new(
                local_value(&p),
                string("_value"),
            ))])
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn converts_when_field_assigned() {
        let t = global("T");
        let p = local("p");
        let block = Block(vec![method_assignment(
            t,
            "Set",
            vec![p.clone()],
            Block(vec![Assign::new(
                vec![LValue::Index(Index::new(local_value(&p), string("x")))],
                vec![number(1.0)],
            )
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn converts_when_method_called_colon_style_elsewhere() {
        let t = global("T");
        let p = local("p");
        let obj = local("obj");
        let block = Block(vec![
            method_assignment(
                t,
                "Run",
                vec![p.clone()],
                Block(vec![Return::new(vec![RValue::Index(Index::new(
                    local_value(&p),
                    string("Public"),
                ))])
                .into()]),
            ),
            method_call_stmt(local_value(&obj), "Run", vec![]),
        ]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn converts_receiver_deref_inside_nested_closure() {
        let t = global("T");
        let p = local("p");
        let inner = Function {
            parameters: vec![],
            body: Block(vec![Return::new(vec![RValue::Index(Index::new(
                local_value(&p),
                string("_x"),
            ))])
            .into()]),
            ..Default::default()
        };
        let nested_closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(inner))),
            upvalues: Vec::new(),
        });
        let f = local("f");
        let block = Block(vec![method_assignment(
            t,
            "Get",
            vec![p.clone()],
            Block(vec![Assign::new(
                vec![LValue::Local(f)],
                vec![nested_closure],
            )
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn keeps_dot_when_sibling_name_on_different_prefix() {
        let t = global("T");
        let u = global("U");
        let p = local("p");
        let p2 = local("p");
        let mut block = Block(vec![
            method_assignment(
                t,
                "Update",
                vec![p.clone()],
                Block(vec![method_call_stmt(local_value(&p), "Helper", vec![])]),
            ),
            method_assignment(u, "Helper", vec![p2], Block::default()),
        ]);
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_for_static_util_calling_roblox_api() {
        let util = global("Util");
        let p = local("p");
        let block = Block(vec![method_assignment(
            util,
            "Validate",
            vec![p.clone()],
            Block(vec![method_call_stmt(
                local_value(&p),
                "FindFirstChild",
                vec![string("X")],
            )]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_for_public_field_read_only() {
        let vec_ = global("Vec");
        let p = local("p");
        let block = Block(vec![method_assignment(
            vec_,
            "Mag",
            vec![p.clone()],
            Block(vec![Return::new(vec![RValue::Index(Index::new(
                local_value(&p),
                string("X"),
            ))])
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_for_value_only_argument() {
        let util = global("Util");
        let p = local("p");
        let block = Block(vec![method_assignment(
            util.clone(),
            "Apply",
            vec![p.clone()],
            Block(vec![Call::new(
                RValue::Index(Index::new(util, string("Other"))),
                vec![local_value(&p)],
            )
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_when_param_reassigned() {
        let t = global("T");
        let p = local("p");
        let block = Block(vec![method_assignment(
            t,
            "Get",
            vec![p.clone()],
            Block(vec![
                Return::new(vec![RValue::Index(Index::new(
                    local_value(&p),
                    string("_x"),
                ))])
                .into(),
                Assign::new(
                    vec![LValue::Local(p.clone())],
                    vec![RValue::Literal(Literal::Nil)],
                )
                .into(),
            ]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_when_later_param_is_self() {
        let t = global("T");
        let p = local("p");
        let self_param = local("self");
        let block = Block(vec![method_assignment(
            t,
            "Get",
            vec![p.clone(), self_param],
            Block(vec![Return::new(vec![RValue::Index(Index::new(
                local_value(&p),
                string("_x"),
            ))])
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn keeps_dot_when_body_mentions_self() {
        let t = global("T");
        let p = local("p");
        let self_local = local("self");
        let block = Block(vec![method_assignment(
            t,
            "Get",
            vec![p.clone()],
            Block(vec![
                Assign::new(vec![LValue::Local(self_local)], vec![local_value(&p)]).into(),
                Return::new(vec![RValue::Index(Index::new(
                    local_value(&p),
                    string("_x"),
                ))])
                .into(),
            ]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn suppresses_signal_d_when_also_static_dot_call() {
        let t = global("T");
        let p = local("p");
        let obj = local("obj");
        let tween = global("TweenService");
        let block = Block(vec![
            method_assignment(
                t,
                "Create",
                vec![p.clone()],
                Block(vec![Return::new(vec![RValue::Index(Index::new(
                    local_value(&p),
                    string("X"),
                ))])
                .into()]),
            ),
            method_call_stmt(local_value(&obj), "Create", vec![]),
            Call::new(
                RValue::Index(Index::new(tween, string("Create"))),
                vec![number(1.0)],
            )
            .into(),
        ]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("p"));
    }

    #[test]
    fn idempotent() {
        let t = global("T");
        let p = local("p");
        let block = Block(vec![method_assignment(
            t,
            "Set",
            vec![p.clone()],
            Block(vec![Assign::new(
                vec![LValue::Index(Index::new(local_value(&p), string("x")))],
                vec![number(1.0)],
            )
            .into()]),
        )]);
        let mut block = block;
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
        recover_methods(&mut block);
        assert_eq!(first_param_name(&block, 0).as_deref(), Some("self"));
    }

    #[test]
    fn recurses_into_nested_method_def() {
        let t = global("T");
        let p = local("p");
        let inner_def = method_assignment(
            t,
            "Inner",
            vec![p.clone()],
            Block(vec![Assign::new(
                vec![LValue::Index(Index::new(local_value(&p), string("y")))],
                vec![number(2.0)],
            )
            .into()]),
        );
        let outer_fn = Function {
            parameters: vec![],
            body: Block(vec![inner_def]),
            ..Default::default()
        };
        let outer_closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(outer_fn))),
            upvalues: Vec::new(),
        });
        let setup = local("setup");
        let mut block = Block(vec![Assign::new(
            vec![LValue::Local(setup)],
            vec![outer_closure],
        )
        .into()]);
        recover_methods(&mut block);

        let Statement::Assign(outer_assign) = &block.0[0] else {
            panic!("expected outer assign");
        };
        let RValue::Closure(outer) = &outer_assign.right[0] else {
            panic!("expected outer closure");
        };
        let inner_body = &outer.function.lock().body;
        assert_eq!(first_param_name(inner_body, 0).as_deref(), Some("self"));
    }

    #[test]
    fn skips_method_conversion_when_inner_self_shadows_captured_p0() {
        let t = global("T");
        let p0 = local("p0");
        let inner_self = local("self");
        let inner_fn = Function {
            parameters: vec![inner_self],
            body: Block(vec![Assign::new(
                vec![LValue::Index(Index::new(local_value(&p0), string("flag")))],
                vec![RValue::Literal(Literal::Boolean(true))],
            )
            .into()]),
            ..Default::default()
        };
        let inner_closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(inner_fn))),
            upvalues: Vec::new(),
        });
        let mut block = Block(vec![method_assignment(
            t,
            "Make",
            vec![p0.clone()],
            Block(vec![
                Assign::new(
                    vec![LValue::Index(Index::new(local_value(&p0), string("x")))],
                    vec![number(1.0)],
                )
                .into(),
                Assign::new(
                    vec![LValue::Index(Index::new(local_value(&p0), string("cb")))],
                    vec![inner_closure],
                )
                .into(),
            ]),
        )]);
        recover_methods(&mut block);
        assert_eq!(
            first_param_name(&block, 0).as_deref(),
            Some("p0"),
            "outer p0 must not be renamed to self when captured inside a closure with its own self param"
        );
    }
}
