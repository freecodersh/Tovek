#[cfg(test)]
use crate::inline_temps::{collect_closures_in_statement, collect_usage};
use itertools::Either;
use rustc_hash::{FxHashMap, FxHashSet};
use triomphe::Arc;

use crate::{
    inline_temps::{is_movable_single_value, Usage},
    Binary, BinaryOperation, Block, Call, Global, Index, LValue, Literal, Local, LocalRw, MethodCall,
    RValue, RcLocal, Select, Statement, Table, Traverse, UnaryOperation,
};

const RESERVED_KEYWORDS: &[&str] = &[
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto", "if", "in",
    "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
];

fn local_ptr(local: &RcLocal) -> usize {
    &*local.0 .0 as *const _ as usize
}

#[derive(Clone, Copy)]
enum IdentifierCase {
    LowerCamel,
    Pascal,
    Preserve,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum NameRole {
    Noun,
    Description,
    Callable,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Hint {
    name: String,
    score: u8,
    role: NameRole,
}

const TYPE_HINT_SCORE: u8 = 20;

const ARGUMENT_HINT_SCORE: u8 = 30;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NameLocalOptions {
    pub dont_reuse_var: bool,
    /// How vector constants will print; naming keeps that global free.
    pub vector_spelling: crate::materialize_vectors::VectorSpelling,
}

fn sanitize_with_case(raw: &str, case: IdentifierCase) -> Option<String> {
    let mut chars: Vec<char> = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if chars.is_empty() {
        return None;
    }
    match case {
        IdentifierCase::LowerCamel => crate::name_spelling::lower_camel_in_place(&mut chars),
        IdentifierCase::Pascal if chars[0].is_ascii_lowercase() => {
            chars[0] = chars[0].to_ascii_uppercase();
        }
        _ => {}
    }
    if chars[0].is_ascii_digit() {
        chars.insert(0, '_');
    }
    let name: String = chars.into_iter().collect();
    if name == "_" || name == "self" || RESERVED_KEYWORDS.contains(&name.as_str()) {
        return None;
    }
    Some(name)
}

fn sanitize(raw: &str) -> Option<String> {
    sanitize_with_case(crate::name_spelling::strip_private(raw), IdentifierCase::LowerCamel)
}

fn sanitize_global(raw: &str) -> Option<String> {
    sanitize_with_case(raw, IdentifierCase::LowerCamel)
}

fn sanitize_pascal(raw: &str) -> Option<String> {
    sanitize_with_case(raw, IdentifierCase::Pascal)
}

fn sanitize_preserve(raw: &str) -> Option<String> {
    sanitize_with_case(raw, IdentifierCase::Preserve)
}

/// The param name derived from a field-store destination KEY (`obj.Key = param`)
/// or an attribute key (`obj:SetAttribute("Key", param)`) — both are a literal
/// source identifier naming the value written through them, so they share this
/// helper. Strips a leading `_` (private-field convention: `_balance` ->
/// `balance`) and a trailing type/index digit (`BackgroundColor3` ->
/// `backgroundColor`), and refuses keys no more informative than the honest
/// default `p`: a generic-content word, a single letter, or junk that fails
/// `sanitize`. NO singularization — `self.items = p` means `p` *is* the
/// collection, so `items` is the right name.
pub(crate) fn param_name_from_field_key(key: &str) -> Option<String> {
    const GENERIC_FIELD_KEYS: &[&str] = &[
        "value", "val", "v", "data", "item", "key", "index", "self", "type", "result", "arg", "n",
    ];
    let sanitized = sanitize_with_case(key.trim_start_matches('_'), IdentifierCase::LowerCamel)?;
    let trimmed = sanitized.trim_end_matches(|c: char| c.is_ascii_digit());
    let name = if trimmed.len() >= 2 {
        trimmed.to_string()
    } else {
        sanitized
    };
    if name.len() < 2 || GENERIC_FIELD_KEYS.contains(&name.as_str()) {
        return None;
    }
    Some(name)
}

fn connection_name(signal: &RValue) -> String {
    let event = match signal {
        RValue::Index(index) => index_key(index).map(str::to_string),
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call))
            if matches!(call.method.as_str(), "GetPropertyChangedSignal" | "GetAttributeChangedSignal") =>
        {
            single_string_key(&call.arguments).map(|key| format!("{key}Changed"))
        }
        _ => None,
    };
    event
        .filter(|event| {
            event.starts_with(|c: char| c.is_ascii_alphabetic()) && event.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .and_then(|event| sanitize(&format!("{}Connection", lower_first(&event))))
        .unwrap_or_else(|| "connection".to_string())
}

fn single_string_key(arguments: &[RValue]) -> Option<&str> {
    let mut keys = arguments.iter().filter_map(string_literal);
    let key = keys.next()?;
    keys.next().is_none().then_some(key)
}

fn key_name(key: &str) -> Option<String> {
    if !key.starts_with(|c: char| c.is_ascii_alphabetic())
        || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }
    let screaming = key.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    let joined: String = if screaming {
        key.to_string()
    } else {
        key.split('_')
            .filter(|part| !part.is_empty())
            .enumerate()
            .map(|(index, part)| if index == 0 { part.to_string() } else { capitalize_first(part) })
            .collect()
    };
    param_name_from_field_key(&joined)
}

fn base_name_of(rvalue: &RValue) -> Option<String> {
    match rvalue {
        RValue::Global(global) => std::str::from_utf8(&global.0).ok().and_then(sanitize_global),
        RValue::Index(index) => index_hint(index),
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
            method_call_hint(method_call)
        }
        _ => None,
    }
}

fn module_name_of(path: &RValue) -> Option<String> {
    let name = match path {
        RValue::Global(global) => std::str::from_utf8(&global.0).ok()?,
        RValue::Index(index) => match index.right.as_ref() {
            RValue::Literal(Literal::String(key)) => std::str::from_utf8(key).ok()?,
            _ => return None,
        },
        RValue::Literal(Literal::String(path)) => {
            let mut parts = std::str::from_utf8(path).ok()?.rsplit('/')
                .map(|part| part.strip_suffix(".luau").or_else(|| part.strip_suffix(".lua")).unwrap_or(part));
            let name = parts.find(|part| *part != "init")?.trim_start_matches('@');
            if name.contains('-') {
                return script_module_hint(name);
            }
            return name.starts_with(|c: char| c.is_ascii_alphabetic()).then(|| sanitize_preserve(name))?;
        }
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call))
            if call.method.starts_with("FindFirst") || call.method.starts_with("WaitFor") =>
        {
            match call.arguments.first() {
                Some(RValue::Literal(Literal::String(arg))) => std::str::from_utf8(arg).ok()?,
                _ => return None,
            }
        }
        _ => return None,
    };
    sanitize_preserve(name)
}

fn reads_private_field(value: &RValue, name: &str) -> bool {
    let value = match value {
        RValue::Binary(binary) if binary.operation == BinaryOperation::Or => &*binary.left,
        value => value,
    };
    let RValue::Index(index) = value else { return false };
    index_key(index).is_some_and(|key| {
        crate::name_spelling::strip_private(key).len() < key.len() && sanitize(key).as_deref() == Some(name)
    })
}

fn index_hint(index: &Index) -> Option<String> {
    if let RValue::Literal(Literal::String(key)) = &*index.right {
        let key = std::str::from_utf8(key).ok()?;
        if let (RValue::Global(library), "create" | "new") = (&*index.left, key)
            && let Ok(library) = std::str::from_utf8(&library.0)
        {
            return sanitize(&format!("{key}{}", capitalize_first(library)));
        }
        return sanitize(key);
    }
    None
}

fn call_hint(call: &Call) -> Option<String> {
    call_hint_of(&call.value, &call.arguments)
}

fn call_hint_of(callee: &RValue, arguments: &[RValue]) -> Option<String> {
    if let RValue::Global(global) = callee
        && global.0.as_slice() == b"require"
        && arguments.len() == 1
    {
        return match module_name_of(&arguments[0]) {
            Some(name) if name.eq_ignore_ascii_case("parent") => Some("parentModule".to_string()),
            Some(name) => Some(name),
            None => Some("module".to_string()),
        };
    }
    if let RValue::MethodCall(inner) = callee
        && inner.method == "New"
        && let Some(RValue::Literal(Literal::String(arg))) = inner.arguments.first()
    {
        return std::str::from_utf8(arg).ok().and_then(sanitize);
    }
    if let RValue::Local(local) = callee
        && arguments.len() == 1
        && local.0 .0.lock().0.as_deref() == Some("peek")
    {
        return rvalue_hint(&arguments[0]);
    }
    if let Some((namespace, member)) = static_callee_of(callee) {
        let argument_count = arguments.len();
        if argument_count == 1
            && matches!(
                (namespace, member),
                (None, "peek")
                    | (Some("math"), "floor" | "ceil" | "round" | "abs" | "sqrt" | "rad" | "deg" | "sign")
                    | (Some("string"), "lower" | "upper")
                    | (Some("table"), "freeze")
            )
            && let Some(name) = rvalue_hint(&arguments[0])
        {
            return Some(name);
        }
        match (namespace, member) {
            (None, "typeof" | "type") if argument_count == 1 => {
                return Some("typeName".to_string());
            }
            (None, "getmetatable") => return Some("metatable".to_string()),
            (None, "assert") => return arguments.first().and_then(rvalue_hint),
            (Some("coroutine"), "running" | "create" | "wrap")
            | (Some("task"), "spawn" | "defer" | "delay") => return Some("thread".to_string()),
            (Some("table"), "find") => return Some("index".to_string()),
            (Some("debug"), "traceback") => return Some("traceback".to_string()),
            (Some("vector"), "create") => return Some("vector".to_string()),
            (Some("buffer"), "create") => return Some("buf".to_string()),
            (_, "scoped" | "innerScope" | "deriveScope") => return Some("scope".to_string()),
            (Some(_), "get" | "Get") => {
                if let Some(name) = single_string_key(arguments).and_then(key_name) {
                    return Some(name);
                }
            }
            _ => {}
        }
        if !matches!(namespace, Some("math" | "string" | "os" | "bit32" | "utf8" | "coroutine"))
            && let Some(result) = verb_result_name(member)
        {
            return Some(result.to_string());
        }
    }
    if let RValue::Global(global) = callee
        && matches!(global.0.as_slice(), b"tonumber" | b"tostring")
        && arguments.len() == 1
    {
        return rvalue_hint(&arguments[0]);
    }
    if arguments.is_empty() {
        let is_time = match callee {
            RValue::Global(g) => g.0.as_slice() == b"tick",
            RValue::Index(index) => {
                global_name(&index.left) == Some("os")
                    && matches!(index_key(index), Some("clock") | Some("time"))
            }
            _ => false,
        };
        if is_time {
            return Some("now".to_string());
        }
    }
    if let RValue::Index(index) = callee
        && let RValue::Literal(Literal::String(method)) = &*index.right
    {
        let method = method.as_slice();
        if method == b"new" {
            if let Some(RValue::Literal(Literal::String(arg))) = arguments.first()
                && let Some(name) = std::str::from_utf8(arg).ok().and_then(sanitize)
            {
                return Some(name);
            }
            return constructor_type_name(&index.left);
        }
        if matches!(
            method,
            b"fromRGB" | b"fromHSV" | b"fromHex" | b"fromName" | b"fromAxis"
        ) || method.starts_with(b"from")
            || method.starts_with(b"From")
            || matches!(method, b"Angles" | b"lookAt" | b"lookAlong")
        {
            return constructor_type_name(&index.left);
        }
    }
    None
}

fn instance_constructor_hint(rvalue: &RValue) -> Option<String> {
    let (RValue::Call(call) | RValue::Select(Select::Call(call))) = rvalue else {
        return None;
    };
    let RValue::Index(callee) = &*call.value else {
        return None;
    };
    if global_name(&callee.left) != Some("Instance") || index_key(callee) != Some("new") {
        return None;
    }
    call.arguments
        .first()
        .and_then(string_literal)
        .and_then(sanitize)
}

fn is_instance_compatible_placeholder(rvalue: &RValue) -> bool {
    matches!(rvalue, RValue::Literal(Literal::Nil))
}

fn is_constructor_type_name(value: &RValue, name: &str) -> bool {
    if let RValue::Call(call) | RValue::Select(Select::Call(call)) = value
        && let RValue::Index(index) = &*call.value
    {
        constructor_type_name(&index.left).as_deref() == Some(name)
    } else {
        false
    }
}

fn constructor_type_name(receiver: &RValue) -> Option<String> {
    if matches!(global_name(receiver), Some("Vector2" | "Vector3")) {
        return base_name_of(receiver);
    }
    if global_name(receiver) == Some("CFrame") {
        return Some("cframe".to_string());
    }
    let base = base_name_of(receiver)?;
    let trimmed = base.trim_end_matches(|c: char| c.is_ascii_digit());
    Some(if trimmed.is_empty() {
        base
    } else {
        trimmed.to_string()
    })
}

fn strip_predicate_prefix(name: &str) -> Option<&str> {
    const PREDICATE_PREFIXES: &[&str] = &["is", "has"];
    for prefix in PREDICATE_PREFIXES {
        if let Some(rest) = name.strip_prefix(prefix)
            && rest.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            return Some(rest);
        }
    }
    None
}

fn only_returned_local(body: &Block) -> Option<RcLocal> {
    fn visit(block: &Block, found: &mut Option<RcLocal>) -> bool {
        block.0.iter().all(|statement| {
            let own = match statement {
                Statement::Return(ret) => match ret.values.as_slice() {
                    [RValue::Local(local)] => match found {
                        Some(other) => other == local,
                        None => {
                            *found = Some(local.clone());
                            true
                        }
                    },
                    _ => false,
                },
                _ => true,
            };
            own && match statement {
                Statement::If(branch) => visit(&branch.then_block.lock(), found) && visit(&branch.else_block.lock(), found),
                Statement::While(node) => visit(&node.block.lock(), found),
                Statement::Repeat(node) => visit(&node.block.lock(), found),
                Statement::NumericFor(node) => visit(&node.block.lock(), found),
                Statement::GenericFor(node) => visit(&node.block.lock(), found),
                _ => true,
            }
        })
    }
    let mut found = None;
    visit(body, &mut found).then_some(found).flatten()
}

/// The descriptive subject of a factory/getter function name: `getOwnPlot` ->
/// `OwnPlot`, `createButton` -> `Button`, `normalizeContentId` -> `ContentId`.
/// Returns `None` unless the name starts with an allow-listed verb *immediately
/// followed by an uppercase letter*, so non-verbs (`getter`, `island`) and bare
/// verbs (`get`) are left alone. The remainder keeps its original case for the
/// caller to `sanitize` into lowerCamel.
///
/// A compound factory verb (`getOrCreate`/`findOrCreate`/...) is stripped as a
/// *whole phrase* — `getOrCreateFXPart` -> `fXPart`, NOT `orCreateFXPart` (a
/// garbage identifier). The allow-list is deliberately small and ground-truth
/// verified: only verbs that strip to a noun reading as the produced value are
/// included. Notably `summarize` is excluded (`summarizeStatus` -> `status`
/// inverts a summary-of-status into a status), as are weak/ambiguous verbs
/// (`process`, `apply`, `use`, `handle`, `update`).
///
/// A stripped remainder whose leading PascalCase word is a preposition or
/// conjunction is REFUSED (`cloneFromNode` -> `FromNode` -> *refused*, keeps `v`;
/// `cloneAndPosition` -> `AndPosition` -> *refused*): such a name reads as a
/// qualifier ("from node", "and position"), not as the produced value, so it is
/// worse than the generic `vN`. Catches the verb+preposition+noun shape the
/// compound `getOr…`/`findOr…` rule does not.
pub(crate) fn strip_verb_prefix(name: &str) -> Option<&str> {
    fn noun_like(rest: &str) -> Option<&str> {
        if rest.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && !starts_with_connective(rest)
        {
            Some(rest)
        } else {
            None
        }
    }
    const COMPOUND: &[&str] = &["getOr", "findOr", "getAnd", "findAnd"];
    const SECOND_VERBS: &[&str] = &["Create", "Make", "Build", "Get", "Find", "Spawn"];
    for compound in COMPOUND {
        if let Some(rest) = name.strip_prefix(compound)
            && rest.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            for verb in SECOND_VERBS {
                if let Some(tail) = rest.strip_prefix(verb) {
                    return noun_like(tail);
                }
            }
            return noun_like(rest);
        }
    }
    const VERBS: &[&str] = &[
        "get",
        "find",
        "create",
        "clone",
        "resolve",
        "ensure",
        "build",
        "make",
        "normalize",
    ];
    let (verb, rest) = name.split_at(name.find(|c: char| c.is_ascii_uppercase())?);
    if VERBS.contains(&verb) {
        return noun_like(rest);
    }
    None
}

fn starts_with_connective(rest: &str) -> bool {
    const CONNECTIVES: &[&str] = &[
        "and", "or", "from", "to", "with", "by", "of", "in", "for", "on", "into", "out", "off",
        "via", "at", "as", "the", "a",
    ];
    let mut chars = rest.chars();
    let mut word = String::new();
    if let Some(first) = chars.next() {
        word.push(first.to_ascii_lowercase());
    }
    for c in chars {
        if c.is_ascii_uppercase() {
            break;
        }
        word.push(c);
    }
    CONNECTIVES.contains(&word.as_str())
}

fn method_call_hint(method_call: &MethodCall) -> Option<String> {
    let method = method_call.method.as_str();
    if matches!(method, "GetService" | "extend")
        && let Some(RValue::Literal(Literal::String(arg))) = method_call.arguments.first()
    {
        return std::str::from_utf8(arg).ok().and_then(sanitize_pascal);
    }
    if (method.starts_with("FindFirst") || method.starts_with("WaitFor"))
        && let Some(RValue::Literal(Literal::String(arg))) = method_call.arguments.first()
    {
        return std::str::from_utf8(arg).ok().and_then(sanitize);
    }
    if method == "GetAttribute"
        && let Some(RValue::Literal(Literal::String(arg))) = method_call.arguments.first()
    {
        return std::str::from_utf8(arg).ok().and_then(sanitize);
    }
    match method {
        "Connect" | "Once" | "ConnectParallel" | "connect" => return Some(connection_name(&method_call.value)),
        "LoadAnimation" => return Some("track".to_string()),
        "Clone" => return Some("clone".to_string()),
        "Raycast" => return Some("raycastResult".to_string()),
        _ => {}
    }
    if matches!(method, "Get" | "get")
        && let Some(name) = single_string_key(&method_call.arguments).and_then(key_name)
    {
        return Some(name);
    }
    if let Some(rest) = method.strip_prefix("Get")
        && !rest.is_empty()
    {
        return sanitize(rest);
    }
    if method == "New"
        && let Some(RValue::Literal(Literal::String(arg))) = method_call.arguments.first()
    {
        return std::str::from_utf8(arg).ok().and_then(sanitize);
    }
    if (method.ends_with("Of") || method.ends_with("By"))
        && method.len() > 2
        && let Some(key) = first_string_argument(&method_call.arguments)
    {
        return sanitize(key);
    }
    if matches!(method, "lower" | "upper") && method_call.arguments.is_empty() {
        return rvalue_hint(&method_call.value);
    }
    None
}

fn binary_lookup_method_call(binary: &Binary) -> Option<&MethodCall> {
    match binary.operation {
        BinaryOperation::And => match &*binary.right {
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                Some(method_call)
            }
            _ => None,
        },
        BinaryOperation::Or => match &*binary.left {
            RValue::Binary(inner) => binary_lookup_method_call(inner),
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                Some(method_call)
            }
            _ => None,
        },
        _ => None,
    }
}

fn dynamic_child_lookup_rvalue_hint(rvalue: &RValue) -> Option<String> {
    fn lookup(rvalue: &RValue) -> Option<&MethodCall> {
        match rvalue {
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                Some(method_call)
            }
            RValue::Binary(binary) if binary.operation == BinaryOperation::And => {
                lookup(&binary.right)
            }
            RValue::Binary(binary)
                if binary.operation == BinaryOperation::Or
                    && matches!(&*binary.right, RValue::Literal(Literal::Nil)) =>
            {
                lookup(&binary.left)
            }
            _ => None,
        }
    }

    let method_call = lookup(rvalue)?;
    (CHILD_LOOKUP_METHODS.contains(&method_call.method.as_str())
        && !method_call.arguments.is_empty()
        && method_call.arguments.first().and_then(string_literal).is_none())
    .then(|| "child".to_string())
}

fn binary_value_hint(binary: &Binary) -> Option<String> {
    match binary.operation {
        BinaryOperation::Or => rvalue_hint(&binary.left),
        BinaryOperation::And => rvalue_hint(&binary.right),
        _ => None,
    }
}

fn boolean_subject_key(rvalue: &RValue) -> Option<&str> {
    match rvalue {
        RValue::Index(index) => index_key(index),
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call))
            if method_call.method == "GetAttribute" =>
        {
            method_call.arguments.first().and_then(string_literal)
        }
        _ => None,
    }
}

fn bool_literal(rvalue: &RValue) -> Option<bool> {
    if let RValue::Literal(Literal::Boolean(b)) = rvalue {
        Some(*b)
    } else {
        None
    }
}

fn boolean_compare_hint(rvalue: &RValue) -> Option<String> {
    let RValue::Binary(binary) = rvalue else {
        return None;
    };
    let positive = match binary.operation {
        BinaryOperation::Equal => true,
        BinaryOperation::NotEqual => false,
        _ => return None,
    };
    let (subject, literal) = match (bool_literal(&binary.left), bool_literal(&binary.right)) {
        (None, Some(b)) => (&*binary.left, b),
        (Some(b), None) => (&*binary.right, b),
        _ => return None,
    };
    if positive != literal {
        return None;
    }
    sanitize(boolean_subject_key(subject)?.trim_start_matches('_'))
}

fn is_generic_lookup_child(name: &str) -> bool {
    matches!(
        name,
        "client"
            | "server"
            | "main"
            | "frame"
            | "container"
            | "holder"
            | "wrapper"
            | "object"
            | "model"
            | "folder"
            | "root"
            | "gui"
            | "ui"
    )
}

fn is_default_name(name: &str) -> bool {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    stem == "v" || stem == "p"
}

fn is_generic_semantic_name(name: &str) -> bool {
    is_default_name(name)
        || matches!(
            name,
            "_" | "i" | "j" | "k" | "n" | "x" | "y" | "fn" | "key" | "value" | "values" | "item" | "result"
        )
}

fn is_constant_identifier(name: &str) -> bool {
    let mut has_letter = false;
    !name.is_empty()
        && name.chars().all(|character| {
            has_letter |= character.is_ascii_uppercase();
            character.is_ascii_uppercase() || character.is_ascii_digit() || character == '_'
        })
        && has_letter
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

fn name_ends_with_word(parent: &str, child: &str) -> bool {
    parent
        .to_ascii_lowercase()
        .ends_with(&child.to_ascii_lowercase())
}

const METHOD_NOUN_SCORE: u8 = 24;

/// The static callee of a call: `(None, "require")` for a global function,
/// `(Some("math"), "floor")` for a library function on a global namespace,
/// `(Some(""), "merge")` for a member of a non-global table (`utils.merge`).
/// A local or computed callee yields `None`.
/// Fusion's `use`/`peek`, spelled `use2`, `peek3`, ... in a nested scope.
pub(crate) fn is_state_reader(name: &str) -> bool {
    matches!(name.trim_end_matches(|c: char| c.is_ascii_digit()), "use" | "peek")
}

/// The value read from a state object named `state`: `textState` -> `text`,
/// `deviceScale` -> `currentDeviceScale`. A generic state name (`value`,
/// `computed`) says nothing about its value.
pub(crate) fn state_value_name(state: &str) -> Option<String> {
    let base = crate::name_spelling::strip_private(state.trim_end_matches(|c: char| c.is_ascii_digit()));
    if is_default_name(state)
        || is_generic_semantic_name(base)
        || matches!(base, "computed" | "fallback" | "output" | "object" | "child" | "length" | "update" | "state" | "scope")
    {
        return None;
    }
    if let Some(stem) = base.strip_suffix("State")
        && !stem.is_empty()
    {
        return sanitize(stem);
    }
    match base.strip_prefix("current") {
        Some(rest) if rest.starts_with(|c: char| c.is_ascii_uppercase()) => sanitize(rest),
        _ => sanitize(&format!("current{}", capitalize_first(base))),
    }
}

fn alias_callee(value: &RValue) -> Option<RValue> {
    match value {
        RValue::Global(global) => Some(RValue::Global(Global::new(global.0.clone()))),
        RValue::Index(index) => {
            let key = index_key(index)?;
            let namespace = match &*index.left {
                RValue::Global(namespace) => namespace.0.clone(),
                RValue::Local(_) => Vec::new(),
                _ => return None,
            };
            let key = RValue::Literal(Literal::String(key.as_bytes().to_vec()));
            Some(RValue::Index(Index::new(RValue::Global(Global::new(namespace)), key)))
        }
        _ => None,
    }
}

fn static_callee(call: &Call) -> Option<(Option<&str>, &str)> {
    static_callee_of(&call.value)
}

fn static_callee_of(callee: &RValue) -> Option<(Option<&str>, &str)> {
    match callee {
        RValue::Global(global) => std::str::from_utf8(&global.0).ok().map(|name| (None, name)),
        RValue::Index(index) => {
            let member = index_key(index)?;
            let namespace = match &*index.left {
                RValue::Global(namespace) => std::str::from_utf8(&namespace.0).ok()?,
                _ => "",
            };
            Some((Some(namespace), member))
        }
        _ => None,
    }
}

/// What a function named like a type builds: `FrameClock` -> `frameClock`.
/// A leading verb or a trailing `New`/`Of` is dropped as for a camelCase
/// callee (`GetState` -> `state`, `PropertyOf` -> `property`). Only a
/// PascalCase name with a lowercase letter, so `PI`-style constants say
/// nothing.
pub(crate) fn type_call_name(callee: &str) -> Option<String> {
    if !callee.starts_with(|c: char| c.is_ascii_uppercase()) || !callee.contains(|c: char| c.is_ascii_lowercase()) {
        return None;
    }
    let lowered = lower_first(callee);
    let noun = strip_verb_prefix(&lowered).or_else(|| strip_predicate_prefix(&lowered)).unwrap_or(&lowered);
    let noun = ["New", "Of"]
        .iter()
        .find_map(|suffix| noun.strip_suffix(suffix).filter(|rest| rest.len() > 1))
        .unwrap_or(noun);
    sanitize(noun)
}

fn lower_first(name: &str) -> String {
    let mut name = name.to_string();
    if let Some(first) = name.get_mut(..1) {
        first.make_ascii_lowercase();
    }
    name
}

fn verb_result_name(name: &str) -> Option<&'static str> {
    Some(match lower_first(name).as_str() {
        "merge" | "deepMerge" | "shallowMerge" => "merged",
        "clone" | "deepClone" | "shallowClone" => "clone",
        "copy" | "deepCopy" | "shallowCopy" => "copy",
        "sort" => "sorted",
        "filter" => "filtered",
        "map" => "mapped",
        "parse" => "parsed",
        "format" => "formatted",
        "load" => "loaded",
        "fetch" => "fetched",
        "split" => "parts",
        "join" | "concat" => "joined",
        "trim" => "trimmed",
        "round" => "rounded",
        "clamp" => "clamped",
        "lerp" => "lerped",
        "freeze" => "frozen",
        "reverse" => "reversed",
        "shuffle" => "shuffled",
        "flatten" => "flattened",
        "encode" => "encoded",
        "decode" => "decoded",
        "serialize" => "serialized",
        "deserialize" => "deserialized",
        "compress" => "compressed",
        "decompress" => "decompressed",
        "normalize" => "normalized",
        "resolve" => "resolved",
        "instantiate" => "instance",
        "wrap" => "wrapped",
        "unwrap" => "unwrapped",
        "hash" => "hash",
        "compute" => "computed",
        "calculate" => "calculated",
        "sum" => "sum",
        "count" => "count",
        "measure" => "measured",
        "sample" => "sample",
        "convert" => "converted",
        "scale" => "scaled",
        "rotate" => "rotated",
        "translate" => "translated",
        "transform" => "transformed",
        "interpolate" => "interpolated",
        "smooth" => "smoothed",
        "snap" => "snapped",
        "mix" => "mixed",
        "blend" => "blended",
        "invert" => "inverted",
        "escape" => "escaped",
        "unescape" => "unescaped",
        "pad" => "padded",
        "combine" => "combined",
        "reduce" => "reduced",
        "aggregate" => "aggregated",
        "extend" => "extended",
        "choose" => "chosen",
        "tween" => "tween",
        "spring" => "spring",
        "diff" => "diff",
        _ => return None,
    })
}

fn is_action_verb(name: &str) -> bool {
    const VERBS: &[&str] = &[
        "invoke", "fire", "destroy", "set", "add", "remove", "update", "apply", "play", "stop",
        "pause", "resume", "wait", "connect", "disconnect", "clear", "reset", "save", "send",
        "emit", "register", "unregister", "bind", "unbind", "call", "run", "start", "init",
        "initialize", "push", "pop", "insert", "append", "prepend", "attach", "detach", "move",
        "show", "hide", "toggle", "enable", "disable", "cancel", "kick", "ban", "teleport",
        "print", "warn", "log", "sub", "gsub", "gmatch", "find", "rep", "byte", "len", "get",
        "put", "delete", "dispose", "cleanup", "clean", "close", "open", "notify", "dispatch",
        "trigger", "listen", "subscribe", "unsubscribe", "mount", "unmount", "refresh", "reload",
        "flush", "tick", "step", "advance", "execute", "exec", "perform", "do", "process",
        "handle", "on", "once", "await", "yield", "suspend", "throw", "raise", "error",
        "assert", "check", "verify", "test", "ensure", "require", "use", "try", "catch",
        "finally", "then", "defer", "delay", "schedule", "queue", "enqueue", "dequeue",
        "publish", "broadcast", "replicate", "sync", "animate", "change", "modify", "mutate",
        "configure", "setup", "install", "uninstall", "write", "read", "seek", "scan", "walk",
        "visit", "iterate", "loop", "repeat", "retry", "abort", "exit", "quit", "kill", "spawn",
        "respawn", "restore", "backup", "store", "focus", "blur", "select", "deselect",
        "highlight", "draw", "paint", "erase", "validate", "sanitize", "bump", "increment",
        "decrement", "accumulate", "watch", "observe", "poll", "ping", "post", "patch",
        "make", "create", "build", "new", "destruct", "construct", "release", "acquire",
        "lock", "unlock", "grant", "revoke", "give", "take", "drop", "pick", "equip",
        "unequip", "cast", "reject", "fulfill", "finish", "complete", "begin", "end", "peek",
        "seed", "activate", "deactivate", "trace", "debug", "prepare", "compose", "invalidate",
        "mark", "unmark", "tag", "untag", "swap", "exchange", "replace", "assign", "reconcile",
        "render", "draw", "consume", "produce", "emit", "collect", "gather", "dump", "seek",
    ];
    static SET: std::sync::LazyLock<FxHashSet<&str>> = std::sync::LazyLock::new(|| VERBS.iter().copied().collect());
    SET.contains(name)
}

fn strip_method_verb_prefix(name: &str) -> Option<&str> {
    const VERBS: &[&str] = &[
        "next", "to", "compute", "calculate", "load", "fetch", "read", "parse", "render",
        "spawn", "generate", "request", "query", "select", "pick", "choose", "derive",
        "extract", "collect", "gather", "lookup", "search", "detect", "determine", "evaluate",
        "measure", "sample", "allocate", "register", "compose", "new", "open", "acquire",
        "obtain", "retrieve", "wrap", "as",
    ];
    let (verb, rest) = name.split_at(name.find(|c: char| c.is_ascii_uppercase())?);
    (VERBS.contains(&verb) && !starts_with_connective(rest)).then_some(rest)
}

fn query_result_noun(name: &str) -> &str {
    for (index, character) in name.char_indices().skip(1) {
        if !character.is_ascii_uppercase() { continue; }
        for qualifier in ["From", "With", "By", "On"] {
            if qualifier == "On" && !name[index..].match_indices("With").any(|(offset, _)|
                name[index + offset + 4..].chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            { continue; }
            if let Some(tail) = name[index..].strip_prefix(qualifier)
                && tail.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && index >= 3
            {
                return &name[..index];
            }
        }
    }
    name
}

/// What a call of a helper named `callee` gives back, read off its leading
/// verb: `loadTrack` -> `track`, `getOwnPlot` -> `ownPlot`, `findItemByName`
/// -> `item`. `None` without such a verb: a helper name that is itself a verb
/// (`fade`) names an action, not its result.
pub(crate) fn helper_result_noun(callee: &str) -> Option<String> {
    let lowered = lower_first(crate::name_spelling::strip_private(callee));
    let rest = strip_verb_prefix(&lowered).or_else(|| strip_method_verb_prefix(&lowered))?;
    let noun = if lowered.starts_with("get") || lowered.starts_with("find") { query_result_noun(rest) } else { rest };
    if noun.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) {
        return sanitize(&noun.to_ascii_lowercase());
    }
    sanitize(noun)
}

fn callee_noun_hint(name: &str) -> Option<String> {
    let name = crate::name_spelling::strip_private(name);
    if name.is_empty() {
        return None;
    }
    if let Some(rest) = strip_predicate_prefix(name) {
        return sanitize(rest);
    }
    let lowered = lower_first(name);
    if let Some(rest) =
        strip_verb_prefix(&lowered).or_else(|| strip_method_verb_prefix(&lowered))
    {
        let noun = if lowered.starts_with("get") || lowered.starts_with("find") {
            query_result_noun(rest)
        } else { rest };
        return sanitize(noun);
    }
    if let Some(result) = verb_result_name(name) {
        return Some(result.to_string());
    }
    let leading_word: String = lowered
        .chars()
        .take_while(|c| !c.is_ascii_uppercase())
        .collect();
    if is_action_verb(&lowered)
        || is_action_verb(&leading_word)
        || starts_with_connective(name)
        || name.len() < 3
    {
        return None;
    }
    let trimmed = name
        .strip_suffix("Of")
        .or_else(|| name.strip_suffix("By"))
        .unwrap_or(name);
    if trimmed.is_empty() {
        return None;
    }
    sanitize(trimmed)
}

fn first_string_argument(arguments: &[RValue]) -> Option<&str> {
    arguments.iter().find_map(|argument| match argument {
        RValue::Literal(Literal::String(_)) => string_literal(argument),
        RValue::Table(table) if table.0.len() == 1 => {
            let (key, value) = &table.0[0];
            key.is_none().then(|| string_literal(value)).flatten()
        }
        _ => None,
    })
}

pub(crate) fn rvalue_hint(rvalue: &RValue) -> Option<String> {
    match rvalue {
        RValue::Index(index) => index_hint(index),
        RValue::Call(call) | RValue::Select(Select::Call(call)) => call_hint(call),
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
            method_call_hint(method_call)
        }
        RValue::Global(global) => std::str::from_utf8(&global.0).ok().and_then(sanitize_global),
        RValue::Binary(binary) => binary_value_hint(binary),
        RValue::Closure(closure) => closure
            .function
            .lock()
            .name
            .as_deref()
            .and_then(sanitize)
            .or_else(|| Some("fn".to_string())),
        _ => None,
    }
}

fn assignment_hint(rvalue: &RValue, aliases: &FxHashMap<usize, RValue>) -> Option<String> {
    rvalue_hint(rvalue).or_else(|| {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = rvalue else { return None; };
        let RValue::Local(local) = &*call.value else { return None; };
        call_hint_of(aliases.get(&local_ptr(local))?, &call.arguments)
    })
}

fn rvalue_name_role(value: &RValue, name: &str, depth: usize) -> NameRole {
    if depth >= 32 { return NameRole::Description; }
    let (member, arguments) = match value {
        RValue::Call(call) | RValue::Select(Select::Call(call)) =>
            (static_callee(call).map(|(_, member)| member), call.arguments.as_slice()),
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) =>
            (Some(call.method.as_str()), call.arguments.as_slice()),
        RValue::Closure(_) => return NameRole::Callable,
        RValue::Binary(binary) => {
            let source = match binary.operation {
                BinaryOperation::Or => &binary.left,
                BinaryOperation::And => &binary.right,
                _ => return NameRole::Description,
            };
            return rvalue_name_role(source, name, depth + 1);
        }
        _ => return NameRole::Noun,
    };
    if member.and_then(verb_result_name) == Some(name)
        && !matches!(name, "clone" | "copy" | "parts" | "hash" | "sum" | "count" | "sample")
    {
        return NameRole::Description;
    }
    if let [argument] = arguments
        && rvalue_hint(argument).as_deref() == Some(name)
    {
        return rvalue_name_role(argument, name, depth + 1);
    }
    NameRole::Noun
}

fn string_literal(rvalue: &RValue) -> Option<&str> {
    if let RValue::Literal(Literal::String(bytes)) = rvalue {
        std::str::from_utf8(bytes).ok()
    } else {
        None
    }
}

fn index_key(index: &Index) -> Option<&str> {
    string_literal(&index.right)
}

fn global_name(rvalue: &RValue) -> Option<&str> {
    if let RValue::Global(global) = rvalue {
        std::str::from_utf8(&global.0).ok()
    } else {
        None
    }
}

fn class_name_hint(class_name: &str) -> Option<String> {
    match class_name {
        "BasePart" | "Part" | "MeshPart" | "UnionOperation" => Some("part".to_string()),
        "Script" | "LocalScript" => Some("script".to_string()),
        "GuiObject" => Some("guiObject".to_string()),
        "GuiButton" | "TextButton" | "ImageButton" => Some("button".to_string()),
        "TextLabel" => Some("label".to_string()),
        "ImageLabel" => Some("image".to_string()),
        "ParticleEmitter" => Some("emitter".to_string()),
        "PointLight" | "SpotLight" | "SurfaceLight" => Some("light".to_string()),
        "RemoteEvent" => Some("remoteEvent".to_string()),
        "RemoteFunction" => Some("remoteFunction".to_string()),
        other => sanitize(other),
    }
}

fn class_hint_family(class_name: &str) -> String {
    match class_name {
        "BasePart" | "Part" | "MeshPart" | "UnionOperation" => "part".to_string(),
        "Script" | "LocalScript" | "ModuleScript" | "BaseScript" => "script".to_string(),
        "ParticleEmitter" | "Beam" | "Trail" => "effect".to_string(),
        "GuiObject" | "GuiButton" | "TextButton" | "ImageButton" | "Frame" | "ScrollingFrame"
        | "TextLabel" | "ImageLabel" => "guiObject".to_string(),
        "PointLight" | "SpotLight" | "SurfaceLight" => "light".to_string(),
        other => other.to_string(),
    }
}

fn table_value_name(value: &RValue) -> Option<&str> {
    match value {
        RValue::Index(index) => index_key(index),
        RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call))
            if method_call.method == "GetService"
                || method_call.method.starts_with("FindFirst")
                || method_call.method.starts_with("WaitFor") =>
        {
            method_call.arguments.first().and_then(string_literal)
        }
        _ => None,
    }
}

fn table_collection_hint(table: &Table) -> Option<String> {
    let field_names = table
        .0
        .iter()
        .filter_map(|(key, value)| {
            if key.is_some() {
                return None;
            }
            table_value_name(value)
        })
        .collect::<Vec<_>>();

    if field_names.len() < 2 {
        return None;
    }

    let known_target_folder_count = field_names
        .iter()
        .filter(|name| {
            matches!(
                name.to_ascii_lowercase().as_str(),
                "npcs"
                    | "debris"
                    | "animals"
                    | "characters"
                    | "farm"
                    | "farms"
                    | "plots"
                    | "plants"
                    | "clouds"
                    | "folders"
            )
        })
        .count();

    if known_target_folder_count >= 2 {
        return Some("TargetFolders".to_string());
    }

    if field_names
        .iter()
        .any(|name| name.to_ascii_lowercase().contains("folder"))
    {
        return Some("Folders".to_string());
    }

    None
}

/// A table of required modules (`{ Stroke = require(package.Components.Base.
/// Stroke), ... }`) is named after the deepest plural folder they all live in
/// (`components`), or `modules`.
pub(crate) fn module_table_hint(table: &Table) -> Option<String> {
    let mut common: Option<Vec<&str>> = None;
    for (_, value) in &table.0 {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else {
            return None;
        };
        let (RValue::Global(callee), [path]) = (call.value.as_ref(), call.arguments.as_slice()) else {
            return None;
        };
        if callee.0 != b"require" {
            return None;
        }
        let mut folders = Vec::new();
        let mut node = path;
        while let RValue::Index(index) = node {
            match index_key(index) {
                Some(key) => folders.push(key),
                None => folders.clear(),
            }
            node = &index.left;
        }
        folders.reverse();
        folders.pop();
        common = Some(match common {
            None => folders,
            Some(mut prefix) => {
                let shared = prefix.iter().zip(&folders).take_while(|(a, b)| a == b).count();
                prefix.truncate(shared);
                prefix
            }
        });
    }
    let plural = |folder: &&str| {
        folder.len() > 3
            && folder.ends_with('s')
            && !folder.ends_with("ss")
            && folder.chars().all(|c| c.is_ascii_alphabetic())
    };
    match common?.into_iter().rev().find(plural) {
        Some(folder) => sanitize(&lower_first(folder)),
        None => Some("modules".to_string()),
    }
}

fn strip_script_suffixes(mut name: &str) -> &str {
    loop {
        let Some((stem, suffix)) = name.rsplit_once('.') else {
            return name;
        };
        match suffix.to_ascii_lowercase().as_str() {
            "lua" | "luau" | "client" | "server" | "module" => name = stem,
            _ => return name,
        }
    }
}

fn makes_module(value: &RValue) -> bool {
    match value {
        RValue::Table(_) => true,
        RValue::Call(call) | RValue::Select(Select::Call(call)) =>
            matches!(call.value.as_ref(), RValue::Global(global) if matches!(global.0.as_slice(), b"setmetatable" | b"newproxy")),
        _ => false,
    }
}

/// Complete script-name input to source naming; cache keys must use this same projection.
pub fn script_module_hint(script_name: &str) -> Option<String> {
    let trimmed = script_name.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut parts = trimmed
        .split(['\\', '/'])
        .filter(|part| !part.trim().is_empty())
        .flat_map(|part| {
            let stripped = strip_script_suffixes(part.trim()).trim();
            stripped
                .split('.')
                .filter(|part| !part.trim().is_empty())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut stem = parts.pop().unwrap_or(trimmed).trim();

    if stem.eq_ignore_ascii_case("init") {
        stem = parts
            .pop()
            .map(|part| strip_script_suffixes(part.trim()).trim())
            .unwrap_or("");
    }

    if stem.is_empty()
        || matches!(
            stem.to_ascii_lowercase().as_str(),
            "init" | "client" | "server" | "script" | "localscript" | "modulescript"
        )
    {
        return None;
    }

    let compound = stem
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            let Some(first) = chars.next() else {
                return String::new();
            };
            first.to_ascii_uppercase().to_string() + chars.as_str()
        })
        .collect::<String>();
    if compound.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    sanitize_pascal(&compound)
}

fn state_name_from_setter(setter: &str) -> Option<String> {
    let rest = setter.strip_prefix("set")?;
    if rest.is_empty() || !rest.as_bytes()[0].is_ascii_uppercase() {
        return None;
    }
    sanitize(rest)
}

fn setter_name_for_state(state: &str) -> Option<String> {
    let mut chars = state.chars();
    let first = chars.next()?;
    let mut setter = String::from("set");
    setter.push(first.to_ascii_uppercase());
    setter.extend(chars);
    sanitize_preserve(&setter)
}

fn callable_static_name(rvalue: &RValue) -> Option<&str> {
    match rvalue {
        RValue::Global(global) => std::str::from_utf8(&global.0).ok(),
        RValue::Index(index) => index_key(index),
        _ => None,
    }
}

fn protected_call_result_hint(rvalue: &RValue) -> Option<String> {
    let RValue::Index(index) = rvalue else {
        return None;
    };
    let key = index_key(index)?;
    let getter_name = key
        .strip_prefix("Get")
        .or_else(|| key.strip_prefix("Find"))
        .filter(|rest| !rest.is_empty())?;
    sanitize(getter_name)
}

fn iterator_global<'a>(rvalue: &'a RValue, aliases: &'a FxHashMap<usize, RValue>) -> Option<&'a [u8]> {
    let callee = match rvalue {
        RValue::Local(local) => aliases.get(&local_ptr(local))?,
        callee => callee,
    };
    match callee {
        RValue::Global(global) => Some(global.0.as_slice()),
        _ => None,
    }
}

fn iterator_names(right: &[RValue], aliases: &FxHashMap<usize, RValue>) -> Option<Vec<&'static str>> {
    fn generator_global<'a>(rvalue: &'a RValue, aliases: &'a FxHashMap<usize, RValue>) -> Option<&'a [u8]> {
        match rvalue {
            RValue::Global(_) | RValue::Local(_) => iterator_global(rvalue, aliases),
            RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                generator_global(&call.value, aliases)
            }
            _ => None,
        }
    }
    fn generator_method<'a>(rvalue: &'a RValue, aliases: &FxHashMap<usize, RValue>) -> Option<&'a str> {
        match rvalue {
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                Some(method_call.method.as_str())
            }
            RValue::Call(call) | RValue::Select(Select::Call(call))
                if generator_global(&call.value, aliases)
                    .is_some_and(|name| name == b"ipairs" || name == b"pairs") =>
            {
                call.arguments.first().and_then(|argument| generator_method(argument, aliases))
            }
            RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                generator_method(&call.value, aliases)
            }
            _ => None,
        }
    }
    for rvalue in right {
        if let Some(method) = generator_method(rvalue, aliases) {
            match method {
                "GetChildren" => return Some(vec!["i", "child"]),
                "GetDescendants" => return Some(vec!["i", "descendant"]),
                _ => {}
            }
        }
        if let Some(name) = generator_global(rvalue, aliases) {
            if name == b"ipairs" {
                return Some(vec!["i", "v"]);
            }
            if name == b"pairs" || name == b"next" {
                return Some(vec!["k", "v"]);
            }
        }
    }
    None
}

const IRREGULAR_PLURALS: &[(&str, &str)] = &[
    ("children", "child"), ("people", "person"), ("indices", "index"),
    ("vertices", "vertex"), ("matrices", "matrix"), ("analyses", "analysis"),
    ("crises", "crisis"), ("theses", "thesis"), ("diagnoses", "diagnosis"),
    ("hypotheses", "hypothesis"), ("parentheses", "parenthesis"),
    ("feet", "foot"), ("teeth", "tooth"), ("mice", "mouse"), ("geese", "goose"),
];

fn singularize(name: &str) -> Option<String> {
    if !name.is_ascii() {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    if let Some((_, singular)) = IRREGULAR_PLURALS.iter().find(|(plural, _)| *plural == lower) {
        return Some((*singular).to_string());
    }
    const NON_PLURAL: &[&str] = &[
        "status",
        "data",
        "address",
        "class",
        "process",
        "bonus",
        "physics",
        "analysis",
        "axis",
        "props",
        "series",
        "species",
        "news",
        "progress",
        "pass",
        "mass",
        "boss",
        "loss",
        "glass",
        "lens",
        "gas",
        "basis",
        "access",
        "success",
        "focus",
        "bias",
        "canvas",
        "radius",
        "virus",
        "index",
        "this",
        "kudos",
        "axes",
        "bases",
        "movies",
        "cookies",
        "zombies",
        "rookies",
        "newbies",
        "selfies",
        "calories",
        "brownies",
    ];
    if NON_PLURAL.contains(&lower.as_str()) {
        return None;
    }

    let n = name.len();
    let bytes = name.as_bytes();
    let singular = if let Some(stem) = name.strip_suffix("ies") {
        let prev = stem.chars().last();
        if stem.len() < 3 || prev.is_some_and(|c| "aeiou".contains(c.to_ascii_lowercase())) {
            return None;
        }
        format!("{}y", stem)
    } else if lower.ends_with("ses")
        || lower.ends_with("xes")
        || lower.ends_with("zes")
        || lower.ends_with("ches")
        || lower.ends_with("shes")
    {
        name[..n - 2].to_string()
    } else if lower.ends_with("oes") {
        return None;
    } else if name.ends_with('s') {
        if n < 2 {
            return None;
        }
        let prev = bytes[n - 2].to_ascii_lowercase();
        if prev == b's' || prev == b'i' || prev == b'u' {
            return None;
        }
        name[..n - 1].to_string()
    } else {
        return None;
    };

    if singular.eq_ignore_ascii_case(name) || singular.len() < 2 {
        return None;
    }
    sanitize(&singular)
}

fn element_name(collection: &str) -> Option<String> {
    if is_constant_identifier(collection) {
        let mut words = collection.split('_').filter(|word| !word.is_empty()).map(str::to_ascii_lowercase);
        let name = words.next()? + &words.map(|word| capitalize_first(&word)).collect::<String>();
        return sanitize(&name).and_then(|name| singularize(&name));
    }
    if let Some(singular) = singularize(collection) {
        return Some(singular);
    }
    let base = collection.trim_end_matches(|c: char| c.is_ascii_digit());
    let boundary = |at: usize| {
        at > 0
            && base.as_bytes().get(at).is_some_and(u8::is_ascii_uppercase)
            && base.as_bytes()[at - 1].is_ascii_lowercase()
    };
    if let Some(at) = base.find("By").filter(|&at| boundary(at) && base.as_bytes().get(at + 2).is_some_and(u8::is_ascii_uppercase)) {
        return element_name(&base[..at]);
    }
    if let Some(at) = base.find("To").filter(|&at| boundary(at) && base.as_bytes().get(at + 2).is_some_and(u8::is_ascii_uppercase))
        && ["Id", "Name", "Key", "Index"].iter().any(|key| base[..at].ends_with(key))
    {
        let target = &base[at + 2..];
        return sanitize(&format!("{}{}", target[..1].to_ascii_lowercase(), &target[1..]));
    }
    for suffix in ["List", "Array", "Map", "Dict", "Lookup", "Registry", "Cache", "Table"] {
        if let Some(stem) = base.strip_suffix(suffix)
            && boundary(stem.len())
        {
            return singularize(stem).or_else(|| sanitize(stem));
        }
    }
    None
}

fn fetched_collection(value: &RValue) -> Option<String> {
    let getter = match value {
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => call.method.as_str(),
        RValue::Call(call) | RValue::Select(Select::Call(call)) => static_callee(call)?.1,
        RValue::Binary(binary) if binary.operation == BinaryOperation::Or => return fetched_collection(&binary.left),
        _ => return None,
    };
    let name = ["GetAll", "getAll", "Get", "get"].iter().find_map(|prefix| getter.strip_prefix(prefix))?;
    if matches!(name, "Children" | "Descendants") {
        return None;
    }
    name.starts_with(|c: char| c.is_ascii_uppercase()).then(|| lower_first(name))
}

fn bare_collection(name: &str) -> bool {
    matches!(name.trim_end_matches(|c: char| c.is_ascii_digit()), "list" | "List" | "array" | "Array")
}

fn pluralize(name: &str) -> Option<String> {
    if !name.is_ascii() || name.is_empty() {
        return None;
    }
    if matches!(name, "children" | "people" | "data") {
        return Some(name.to_string());
    }
    if singularize(name).is_some() {
        return Some(name.to_string());
    }
    if name == "visible" {
        return Some("visibility".to_string());
    }
    if let Some(stem) = name.strip_suffix("Entry") {
        return Some(format!("{stem}Entries"));
    }
    if let Some((plural, _)) = IRREGULAR_PLURALS.iter().find(|(_, singular)| *singular == name) {
        return Some((*plural).to_string());
    }
    let bytes = name.as_bytes();
    if name.ends_with('y')
        && bytes.len() >= 2
        && !matches!(
            bytes[bytes.len() - 2].to_ascii_lowercase(),
            b'a' | b'e' | b'i' | b'o' | b'u'
        )
    {
        return Some(format!("{}ies", &name[..name.len() - 1]));
    }
    if name.ends_with('s')
        || name.ends_with('x')
        || name.ends_with('z')
        || name.ends_with("ch")
        || name.ends_with("sh")
    {
        return Some(format!("{name}es"));
    }
    Some(format!("{name}s"))
}

fn unwrap_iter_arg<'a>(rvalue: &'a RValue, aliases: &FxHashMap<usize, RValue>) -> &'a RValue {
    if let RValue::Call(call) | RValue::Select(Select::Call(call)) = rvalue
        && let Some(global) = iterator_global(&call.value, aliases)
        && matches!(global, b"pairs" | b"ipairs" | b"next")
        && let Some(arg) = call.arguments.first()
    {
        return arg;
    }
    rvalue
}

fn is_create_element_call(rvalue: &RValue, aliases: &FxHashSet<usize>) -> bool {
    let call = match rvalue {
        RValue::Call(call) | RValue::Select(Select::Call(call)) => call,
        _ => return false,
    };
    match &*call.value {
        RValue::Index(index) => index_key(index) == Some("createElement"),
        RValue::Global(global) => global.0.as_slice() == b"createElement",
        RValue::Local(local) => aliases.contains(&local_ptr(local)),
        _ => false,
    }
}

fn is_use_ref_call(rvalue: &RValue) -> bool {
    let call = match rvalue {
        RValue::Call(call) | RValue::Select(Select::Call(call)) => call,
        _ => return false,
    };
    match &*call.value {
        RValue::Index(index) => matches!(index_key(index), Some("useRef") | Some("createRef")),
        RValue::Global(global) => matches!(global.0.as_slice(), b"useRef" | b"createRef"),
        _ => false,
    }
}

fn is_callback_key(key: &str) -> bool {
    ["on", "set"].iter().any(|prefix| {
        key.strip_prefix(prefix)
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| c.is_ascii_uppercase())
    })
}

fn rvalue_contains_create_element(rvalue: &RValue, aliases: &FxHashSet<usize>) -> bool {
    is_create_element_call(rvalue, aliases)
        || !rvalue.visit_rvalues(&mut |child| !rvalue_contains_create_element(child, aliases))
}

fn uses_create_element(block: &Block, aliases: &FxHashSet<usize>) -> bool {
    block.0.iter().any(|statement| {
        !statement.visit_rvalues(&mut |rvalue| !rvalue_contains_create_element(rvalue, aliases))
            || match statement {
                Statement::If(r#if) => {
                    uses_create_element(&r#if.then_block.lock(), aliases)
                        || uses_create_element(&r#if.else_block.lock(), aliases)
                }
                Statement::While(r#while) => uses_create_element(&r#while.block.lock(), aliases),
                Statement::Repeat(repeat) => uses_create_element(&repeat.block.lock(), aliases),
                Statement::NumericFor(numeric_for) => {
                    uses_create_element(&numeric_for.block.lock(), aliases)
                }
                Statement::GenericFor(generic_for) => {
                    uses_create_element(&generic_for.block.lock(), aliases)
                }
                _ => false,
            }
    })
}

#[cfg(test)]
fn collect_class_signals(block: &mut Block, out: &mut FxHashSet<usize>) {
    fn note_setmetatable(call: &Call, out: &mut FxHashSet<usize>) {
        if global_name(&call.value) == Some("setmetatable")
            && let Some(RValue::Local(meta)) = call.arguments.get(1)
        {
            out.insert(local_ptr(meta));
        }
    }
    fn note_colon_receiver(method_call: &MethodCall, out: &mut FxHashSet<usize>) {
        if let RValue::Local(receiver) = &*method_call.value {
            out.insert(local_ptr(receiver));
        }
    }

    for statement in &mut block.0 {
        let mut functions = Vec::new();
        statement.post_traverse_values(&mut |value| -> Option<()> {
            match value {
                Either::Right(RValue::Closure(closure)) => {
                    functions.push(closure.function.clone());
                }
                Either::Right(RValue::Call(call))
                | Either::Right(RValue::Select(Select::Call(call))) => note_setmetatable(call, out),
                Either::Right(RValue::MethodCall(method_call))
                | Either::Right(RValue::Select(Select::MethodCall(method_call))) => {
                    note_colon_receiver(method_call, out)
                }
                _ => {}
            }
            None
        });
        match &*statement {
            Statement::Call(call) => note_setmetatable(call, out),
            Statement::MethodCall(method_call) => note_colon_receiver(method_call, out),
            _ => {}
        }

        for function in functions {
            collect_class_signals(&mut function.lock().body, out);
        }
        match &*statement {
            Statement::If(r#if) => {
                collect_class_signals(&mut r#if.then_block.lock(), out);
                collect_class_signals(&mut r#if.else_block.lock(), out);
            }
            Statement::While(r#while) => collect_class_signals(&mut r#while.block.lock(), out),
            Statement::Repeat(repeat) => collect_class_signals(&mut repeat.block.lock(), out),
            Statement::NumericFor(numeric_for) => {
                collect_class_signals(&mut numeric_for.block.lock(), out)
            }
            Statement::GenericFor(generic_for) => {
                collect_class_signals(&mut generic_for.block.lock(), out)
            }
            _ => {}
        }
    }
}

#[cfg(test)]
fn collect_create_element_aliases(block: &mut Block, aliases: &mut FxHashSet<usize>) {
    for statement in &mut block.0 {
        if let Statement::Assign(assign) = &*statement
            && assign.prefix
        {
            for (lvalue, rvalue) in assign.left.iter().zip(assign.right.iter()) {
                if let Some(local) = lvalue.as_local()
                    && let RValue::Index(index) = rvalue
                    && index_key(index) == Some("createElement")
                {
                    aliases.insert(local_ptr(local));
                }
            }
        }

        let mut functions = Vec::new();
        statement.post_traverse_values(&mut |value| -> Option<()> {
            if let Either::Right(RValue::Closure(closure)) = value {
                functions.push(closure.function.clone());
            }
            None
        });
        for function in functions {
            collect_create_element_aliases(&mut function.lock().body, aliases);
        }
        match &*statement {
            Statement::If(r#if) => {
                collect_create_element_aliases(&mut r#if.then_block.lock(), aliases);
                collect_create_element_aliases(&mut r#if.else_block.lock(), aliases);
            }
            Statement::While(r#while) => {
                collect_create_element_aliases(&mut r#while.block.lock(), aliases)
            }
            Statement::Repeat(repeat) => {
                collect_create_element_aliases(&mut repeat.block.lock(), aliases)
            }
            Statement::NumericFor(numeric_for) => {
                collect_create_element_aliases(&mut numeric_for.block.lock(), aliases)
            }
            Statement::GenericFor(generic_for) => {
                collect_create_element_aliases(&mut generic_for.block.lock(), aliases)
            }
            _ => {}
        }
    }
}

#[derive(Default, Clone)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
struct LocalUsage {
    repetition_count: bool,
    count_role_source: Option<usize>,
    buffer_size: bool,
    size_role_source: Option<usize>,
    typeof_non_callable: bool,
    string_fields_read: FxHashSet<String>,
    used_as_callee: bool,
    dynamic_indexed: bool,
    iterated: bool,
    field_written: bool,
    keyed_assign_in_loop: bool,
    create_element_fill_count: u32,
    create_element_fill_in_loop: bool,
    table_insert_in_loop: bool,
    connection_fills: u32,
    unknown_collection_fill: bool,
    collection_value_sources: FxHashSet<FillSource>,
    collection_key_sources: FxHashSet<FillSource>,
    unknown_collection_key: bool,
    unknown_semantic_fill: bool,
    counter_updates: u32,
    counter_invalid_write: bool,
    boolean_writes: u32,
    boolean_invalid_write: bool,
    boolean_guarded: bool,
    elapsed_clock_base: bool,
    clock_writes: u32,
    clock_invalid_write: bool,
    unknown_value_write: bool,
    assignment_name: Option<String>,
    assignment_name_conflict: bool,
    assignment_sources: u8,
    incoming_parameter: bool,
    object_name: Option<String>,
    object_name_conflict: bool,
    returned: bool,
    callback_field_name: Option<String>,
    callback_name_conflict: bool,
    typeof_type: Option<&'static str>,
    typeof_conflict: bool,
    instance_method_seen: bool,
    field_store_key: Option<String>,
    field_store_conflict: bool,
    checked_as: Agreed,
    class_name: Agreed,
    given_metatable: bool,
    fields_declared: usize,
    used_as_key: bool,
    call_results: u8,
    string_method_seen: bool,
    api_slot: Option<&'static str>,
    api_slot_conflict: bool,
    attr_key: Option<String>,
    attr_key_conflict: bool,
    or_default_type: Option<&'static str>,
    or_default_conflict: bool,
    accumulator_updates: u32,
    accumulator_seed: Option<usize>,
    closure_assignment: bool,
    dispatch_name: Agreed,
    dispatch_arms: u8,
    tested_labels: u8,
    reads_by_index: bool,
    indexed_source: bool,
    accumulator_invalid_write: bool,
    empty_table_writes: u32,
    true_fills: u32,
    other_fill: bool,
    extremum: Option<&'static str>,
    extremum_noun: Option<String>,
    extremum_noun_conflict: bool,
    extremum_invalid_write: bool,
    zero_vector_start: bool,
    mean_of: Option<usize>,
    length_taken: bool,
    numeric_indexed: bool,
    props_key_indexed: bool,
    custom_method_seen: bool,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum FillSource {
    Static(Hint),
    Local(usize),
}

fn note_callback_name(local: &RcLocal, name: String, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    match &entry.callback_field_name {
        None => entry.callback_field_name = Some(name),
        Some(existing) if existing != &name => entry.callback_name_conflict = true,
        _ => {}
    }
}

fn is_connection_value(value: &RValue) -> bool {
    match value {
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
            matches!(call.method.as_str(), "Connect" | "Once" | "ConnectParallel" | "connect")
        }
        RValue::Table(table) if !table.0.is_empty() => {
            table.0.iter().all(|(_, value)| is_connection_value(value))
        }
        _ => false,
    }
}

fn table_entry_hint(table: &Table) -> Option<String> {
    let mut stem = None;
    for (key, _) in &table.0 {
        let Some(key) = key.as_ref().and_then(string_literal) else {
            continue;
        };
        let Some(prefix) = key.strip_suffix("Key").filter(|prefix| !prefix.is_empty()) else {
            continue;
        };
        let Some(candidate) = sanitize(prefix) else {
            continue;
        };
        match &stem {
            None => stem = Some(candidate),
            Some(existing) if existing != &candidate => return None,
            _ => {}
        }
    }
    stem.and_then(|stem| sanitize_preserve(&format!("{stem}Entry")))
}

fn fill_source(value: &RValue) -> Option<FillSource> {
    let source = match value {
        RValue::Local(local) => match current_name(local) {
            Some(name) if !is_generic_semantic_name(&name) => FillSource::Static(Hint { name, score: 100, role: NameRole::Noun }),
            _ => FillSource::Local(local_ptr(local)),
        },
        RValue::Table(table) => FillSource::Static(Hint { name: table_entry_hint(table)?, score: 52, role: NameRole::Noun }),
        _ => {
            let name = rvalue_hint(value)?;
            let role = rvalue_name_role(value, &name, 0);
            FillSource::Static(Hint { name, score: 60, role })
        }
    };
    match &source {
        FillSource::Static(hint) if is_generic_semantic_name(&hint.name) => None,
        _ => Some(source),
    }
}

fn note_map_key(local: &RcLocal, key: &RValue, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    if let Some(source) = fill_source(key) {
        entry.collection_key_sources.insert(source);
    } else {
        entry.unknown_collection_key = true;
    }
}

fn note_collection_fill(local: &RcLocal, value: &RValue, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    if matches!(value, RValue::Literal(Literal::Boolean(true))) {
        entry.true_fills += 1;
    } else {
        entry.other_fill = true;
    }
    if is_connection_value(value) {
        entry.connection_fills += 1;
        entry
            .collection_value_sources
            .insert(FillSource::Static(Hint { name: "connection".to_string(), score: 60, role: NameRole::Noun }));
    } else {
        entry.unknown_collection_fill = true;
        if let Some(source) = fill_source(value) {
            entry.collection_value_sources.insert(source);
        } else {
            entry.unknown_semantic_fill = true;
        }
    }
}

fn is_number(value: &RValue, expected: f64) -> bool {
    matches!(value, RValue::Literal(Literal::Number(number)) if *number == expected)
}

fn is_counter_update(local: &RcLocal, value: &RValue) -> bool {
    let RValue::Binary(binary) = value else {
        return false;
    };
    if binary.operation != BinaryOperation::Add {
        return false;
    }
    (matches!(&*binary.left, RValue::Local(source) if local_ptr(source) == local_ptr(local))
        && is_number(&binary.right, 1.0))
        || (is_number(&binary.left, 1.0)
            && matches!(&*binary.right, RValue::Local(source)
                if local_ptr(source) == local_ptr(local)))
}

fn extremum_update<'a>(local: &RcLocal, value: &'a RValue, aliases: &'a FxHashMap<usize, RValue>) -> Option<(&'static str, &'a RValue)> {
    let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else { return None };
    let callee = match call.value.as_ref() {
        RValue::Local(alias) => aliases.get(&local_ptr(alias))?,
        callee => callee,
    };
    let kind = match static_callee_of(callee)? {
        (Some("math"), "max") => "max",
        (Some("math"), "min") => "min",
        _ => return None,
    };
    let is_self = |side: &RValue| matches!(side, RValue::Local(source) if local_ptr(source) == local_ptr(local));
    match call.arguments.as_slice() {
        [own, other] | [other, own] if is_self(own) && !is_self(other) => Some((kind, other)),
        _ => None,
    }
}

fn extremum_start(value: &RValue) -> bool {
    match value {
        RValue::Literal(Literal::Number(_)) => true,
        RValue::Unary(unary) => unary.operation == UnaryOperation::Negate && extremum_start(&unary.value),
        RValue::Index(_) => static_callee_of(value) == Some((Some("math"), "huge")),
        _ => false,
    }
}

fn is_accumulator_update(local: &RcLocal, value: &RValue) -> bool {
    let RValue::Binary(binary) = value else {
        return false;
    };
    if !matches!(binary.operation, BinaryOperation::Add | BinaryOperation::Sub) {
        return false;
    }
    let is_self = |side: &RValue| {
        matches!(side, RValue::Local(source) if local_ptr(source) == local_ptr(local))
    };
    (is_self(&binary.left) && !is_number(&binary.right, 1.0))
        || (binary.operation == BinaryOperation::Add && is_self(&binary.right) && !is_number(&binary.left, 1.0))
}

fn is_zero_vector(value: &RValue, aliases: &FxHashMap<usize, RValue>) -> bool {
    const VECTORS: [(Option<&str>, &str); 3] = [(Some("Vector3"), "new"), (Some("Vector2"), "new"), (Some("vector"), "create")];
    match value {
        RValue::Literal(Literal::Vector(x, y, z)) => [x, y, z].iter().all(|component| **component == 0.0),
        RValue::Literal(Literal::VectorD(x, y, z)) => [x, y, z].iter().all(|component| **component == 0.0),
        RValue::Index(index) => matches!(static_callee_of(value), Some((Some("Vector3" | "Vector2" | "vector"), "zero")))
            && matches!(&*index.left, RValue::Global(_)),
        RValue::Call(call) | RValue::Select(Select::Call(call)) => {
            let callee = match &*call.value {
                RValue::Local(local) => aliases.get(&local_ptr(local)).unwrap_or(&call.value),
                callee => callee,
            };
            static_callee_of(callee).is_some_and(|name| VECTORS.contains(&name))
                && call.arguments.iter().all(|argument| is_number(argument, 0.0))
        }
        _ => false,
    }
}

fn keeps_assignment_role(local: &RcLocal, value: &RValue) -> bool {
    let is_self = |value: &RValue| matches!(value, RValue::Local(source) if source == local);
    match value {
        RValue::Local(_) => is_self(value),
        RValue::Unary(unary) => unary.operation == UnaryOperation::Negate && is_self(&unary.value),
        RValue::Binary(binary) => matches!(binary.operation,
            BinaryOperation::Add | BinaryOperation::Sub | BinaryOperation::Mul | BinaryOperation::Div
            | BinaryOperation::IDiv | BinaryOperation::Mod | BinaryOperation::Pow)
            && (is_self(&binary.left) || is_self(&binary.right)),
        RValue::Call(call) | RValue::Select(Select::Call(call)) => call.arguments.iter().any(is_self),
        RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
            is_self(&call.value) || call.arguments.iter().any(is_self)
        }
        _ => false,
    }
}

fn note_field_declaration(assign: &crate::Assign, usage: &mut FxHashMap<usize, LocalUsage>) {
    if assign.prefix && let [RValue::Index(Index { left: box RValue::Local(object), .. })] = assign.right.as_slice() {
        usage.entry(local_ptr(object)).or_default().fields_declared += 1;
    }
}

fn module_load(value: &RValue) -> Option<Option<&str>> {
    let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else { return None };
    if global_name(&call.value) == Some("require") { return Some(None); }
    let RValue::Index(callee) = &*call.value else { return None };
    let script = call.arguments.first().is_some_and(|first| global_name(first) == Some("script"));
    if !script || !matches!(&*callee.left, RValue::Local(_)) || index_key(callee) != Some("import") { return None; }
    let mut path = call.arguments.last()?;
    while let RValue::Index(index) = path { path = &index.left; }
    Some(match path {
        RValue::Call(package) | RValue::Select(Select::Call(package)) => package.arguments.last().and_then(string_literal),
        path => string_literal(path),
    })
}

fn note_local_write(local: &RcLocal, value: &RValue, aliases: &FxHashMap<usize, RValue>, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    entry.count_role_source = count_role_source(value, 0);
    entry.size_role_source = size_role_source(value, 0);
    if let Some(name) = metatable_name(value) { entry.class_name.note(Some(name)); }
    if let RValue::Table(table) = value {
        for (key, value) in &table.0 {
            if let Some(key) = key { note_object_name(key, Some(value), entry); }
        }
        if table.0.is_empty() {
            entry.empty_table_writes += 1;
        }
    }
    if matches!(value, RValue::Call(_) | RValue::Select(Select::Call(_))) {
        entry.call_results = entry.call_results.saturating_add(1);
    }
    if !matches!(value, RValue::Literal(Literal::Nil)) && !keeps_assignment_role(local, value) {
        entry.assignment_sources = entry.assignment_sources.saturating_add(1);
        match assignment_hint(value, aliases) {
            Some(name) => match &entry.assignment_name {
                None => entry.assignment_name = Some(name),
                Some(previous) if previous != &name => entry.assignment_name_conflict = true,
                _ => {}
            },
            None => entry.assignment_name_conflict = true,
        }
    }
    if is_counter_update(local, value) {
        entry.counter_updates += 1;
    } else if !is_number(value, 0.0) {
        entry.counter_invalid_write = true;
    }
    if let RValue::Binary(binary) = value
        && binary.operation == BinaryOperation::Div
        && let (RValue::Local(sum), RValue::Unary(length)) = (&*binary.left, &*binary.right)
        && length.operation == UnaryOperation::Length
    {
        entry.mean_of = Some(local_ptr(sum));
    }
    match extremum_update(local, value, aliases) {
        Some((kind, other)) if entry.extremum.is_none_or(|seen| seen == kind) && !matches!(other, RValue::Literal(_)) => {
            entry.extremum = Some(kind);
            match (rvalue_hint(other), &entry.extremum_noun) {
                (Some(noun), None) if !entry.extremum_noun_conflict => entry.extremum_noun = Some(noun),
                (Some(noun), Some(seen)) if &noun == seen => {}
                _ => {
                    entry.extremum_noun = None;
                    entry.extremum_noun_conflict = true;
                }
            }
        }
        None if extremum_start(value) => {}
        _ => entry.extremum_invalid_write = true,
    }
    if let RValue::Index(index) = value
        && matches!(&*index.right, RValue::Literal(Literal::Number(_)))
    {
        entry.indexed_source = true;
    }
    if matches!(value, RValue::Closure(_)) {
        entry.closure_assignment = true;
    }
    if is_accumulator_update(local, value) {
        if matches!(value, RValue::Binary(b) if b.operation == BinaryOperation::Add) {
            entry.accumulator_updates += 1;
        }
    } else if let RValue::Local(seed) = value
        && entry.assignment_sources == 1
        && entry.accumulator_updates == 0
        && entry.accumulator_seed.is_none()
    {
        entry.accumulator_seed = Some(local_ptr(seed));
    } else if is_zero_vector(value, aliases) {
        entry.zero_vector_start = true;
    } else if !matches!(value, RValue::Literal(Literal::Number(_)))
        && !is_counter_update(local, value)
    {
        entry.accumulator_invalid_write = true;
    }

    match value {
        RValue::Literal(Literal::Boolean(_)) => entry.boolean_writes += 1,
        RValue::Literal(Literal::Nil) => {}
        _ => entry.boolean_invalid_write = true,
    }

    if is_time_read(value) {
        entry.clock_writes += 1;
    } else if !matches!(value, RValue::Literal(Literal::Nil | Literal::Number(_))) {
        entry.clock_invalid_write = true;
    }
}

fn note_unknown_local_write(local: &RcLocal, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    entry.counter_invalid_write = true;
    entry.accumulator_invalid_write = true;
    entry.boolean_invalid_write = true;
    entry.clock_invalid_write = true;
    entry.extremum_invalid_write = true;
    entry.unknown_value_write = true;
}

fn is_time_read(value: &RValue) -> bool {
    let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else {
        return false;
    };
    if !call.arguments.is_empty() {
        return false;
    }
    match &*call.value {
        RValue::Global(global) => global.0.as_slice() == b"tick",
        RValue::Index(index) => {
            global_name(&index.left) == Some("os")
                && matches!(index_key(index), Some("clock") | Some("time"))
        }
        _ => false,
    }
}

fn note_elapsed_clock_base(binary: &Binary, usage: &mut FxHashMap<usize, LocalUsage>) {
    if binary.operation == BinaryOperation::Sub
        && is_time_read(&binary.left)
        && let RValue::Local(local) = &*binary.right
    {
        usage
            .entry(local_ptr(local))
            .or_default()
            .elapsed_clock_base = true;
    }
}

fn note_call_usage(
    call: &Call,
    in_loop: bool,
    aliases: &FxHashSet<usize>,
    callee_aliases: &FxHashMap<usize, RValue>,
    usage: &mut FxHashMap<usize, LocalUsage>,
) {
    let callee = match &*call.value {
        RValue::Local(local) => callee_aliases.get(&local_ptr(local)).unwrap_or(&call.value),
        callee => callee,
    };
    if static_callee_of(callee) == Some((Some("string"), "rep"))
        && call.arguments.first().and_then(string_literal).is_some()
        && let Some(count) = call.arguments.get(1).and_then(|value| count_role_source(value, 0))
    {
        usage.entry(count).or_default().repetition_count = true;
    }
    if let Some((Some("buffer"), member)) = static_callee_of(callee)
        && crate::naming_api::buffer_arguments(member).first() == Some(&"size")
        && let Some(size) = call.arguments.first().and_then(|value| size_role_source(value, 0))
    {
        usage.entry(size).or_default().buffer_size = true;
    }
    if let RValue::Local(local) = &*call.value {
        usage.entry(local_ptr(local)).or_default().used_as_callee = true;
    }
    if global_name(&call.value) == Some("setmetatable")
        && let Some(RValue::Local(table)) = call.arguments.first()
    {
        usage.entry(local_ptr(table)).or_default().given_metatable = true;
    }
    if global_name(&call.value) == Some("assert")
        && let [condition, message] = call.arguments.as_slice()
        && let Some(name) = string_literal(message).and_then(checked_name)
        && let Some(local) = checked_local(condition)
    {
        usage.entry(local_ptr(local)).or_default().checked_as.note(Some(name));
    }
    if let RValue::Index(index) = callee
        && index_key(index) == Some("insert")
        && let RValue::Global(global) = &*index.left
        && global.0.as_slice() == b"table"
        && let Some(RValue::Local(local)) = call.arguments.first()
    {
        if let Some(value) = call.arguments.get(1) {
            note_collection_fill(local, value, usage);
        }
        let pushes_element = call
            .arguments
            .get(1)
            .is_some_and(|value| is_create_element_call(value, aliases));
        let entry = usage.entry(local_ptr(local)).or_default();
        entry.table_insert_in_loop |= in_loop;
        if in_loop && pushes_element {
            entry.create_element_fill_count += 1;
            entry.create_element_fill_in_loop = true;
        }
    }

    if let RValue::Index(callee) = callee
        && let RValue::Global(namespace) = &*callee.left
        && let Some(member) = string_literal(&callee.right)
    {
        let namespace = namespace.0.as_slice();
        let slots: &[&str] = match (namespace, member) {
            (b"math", "clamp") => &["value", "min", "max"],
            (b"task", "wait") => &["duration"],
            (b"task", "delay") => &["duration", "callback"],
            (b"task", "spawn" | "defer") | (b"coroutine", "wrap" | "create") => &["callback"],
            (b"string", "format") => &["formatString"],
            (
                b"table",
                "insert" | "remove" | "sort" | "concat" | "unpack" | "find" | "clear" | "freeze"
                | "isfrozen" | "maxn",
            ) => &["list"],
            (b"Instance", "new") => &["className", "parent"],
            (b"CFrame", "new") if call.arguments.len() == 1 => &["position"],
            (b"TweenInfo", "new") => &["duration"],
            (b"buffer", member) => crate::naming_api::buffer_arguments(member),
            _ => &[],
        };
        for (argument, slot) in call.arguments.iter().zip(slots) {
            if let RValue::Local(local) = argument {
                note_api_slot(local, slot, usage);
            }
        }
        if namespace == b"string"
            && STRING_METHODS.contains(&member)
            && let Some(RValue::Local(local)) = call.arguments.first()
        {
            usage.entry(local_ptr(local)).or_default().string_method_seen = true;
        }
    }
    if let Some(member) = callable_static_name(callee) {
        let slot = match member {
            "innerScope" => Some("outerScope"),
            "deriveScope" | "doCleanup" => Some("scope"),
            "peek" => Some("state"),
            _ => None,
        };
        if let Some(slot) = slot
            && let Some(RValue::Local(local)) = call.arguments.first()
        {
            note_api_slot(local, slot, usage);
        }
    }
    if let RValue::Global(global) = callee {
        let slots: &[&str] = match global.0.as_slice() {
            b"ipairs" | b"unpack" => &["list"],
            b"next" => {
                if let Some(RValue::Local(local)) = call.arguments.first() {
                    usage.entry(local_ptr(local)).or_default().iterated = true;
                }
                &[]
            }
            b"error" => &["message"],
            b"require" => &["moduleScript"],
            b"pcall" | b"xpcall" => &["callback"],
            _ => &[],
        };
        for (argument, slot) in call.arguments.iter().zip(slots) {
            if let RValue::Local(local) = argument {
                note_api_slot(local, slot, usage);
            }
        }
    }
}

fn type_tag(type_name: &str) -> &'static str {
    match type_name {
        "string" => "string",
        "number" => "number",
        "table" => "table",
        "boolean" => "boolean",
        "nil" => "nil",
        "Instance" => "Instance",
        "function" => "function",
        _ => "other",
    }
}

fn typeof_call_local(rvalue: &RValue) -> Option<&RcLocal> {
    let call = match rvalue {
        RValue::Call(call) | RValue::Select(Select::Call(call)) => call,
        _ => return None,
    };
    let RValue::Global(global) = &*call.value else {
        return None;
    };
    if global.0.as_slice() != b"typeof" && global.0.as_slice() != b"type" {
        return None;
    }
    if call.arguments.len() != 1 {
        return None;
    }
    match &call.arguments[0] {
        RValue::Local(local) => Some(local),
        _ => None,
    }
}

fn type_guard_parts(binary: &Binary) -> Option<(&RcLocal, &str)> {
    if let Some(local) = typeof_call_local(&binary.left)
        && let Some(type_name) = string_literal(&binary.right)
    {
        return Some((local, type_name));
    }
    if let Some(local) = typeof_call_local(&binary.right)
        && let Some(type_name) = string_literal(&binary.left)
    {
        return Some((local, type_name));
    }
    None
}

const INSTANCE_METHODS: &[&str] = &[
    "FindFirstChild",
    "FindFirstChildOfClass",
    "FindFirstChildWhichIsA",
    "FindFirstAncestor",
    "WaitForChild",
    "GetChildren",
    "GetDescendants",
    "GetPivot",
    "PivotTo",
    "Clone",
    "Destroy",
    "GetAttribute",
    "SetAttribute",
    "GetFullName",
    "IsDescendantOf",
    "ScaleTo",
    "GetBoundingBox",
    "IsA",
    "HasTag",
    "AddTag",
    "RemoveTag",
    "GetTags",
    "IsAncestorOf",
    "GetPropertyChangedSignal",
    "FindFirstAncestorOfClass",
    "FindFirstAncestorWhichIsA",
];

const STRING_METHODS: &[&str] = &[
    "sub", "gsub", "gmatch", "match", "find", "lower", "upper", "split", "rep", "byte", "len",
    "format",
];

const VALUE_TYPE_METHODS: &[&str] = &[
    "Lerp", "Dot", "Cross", "Unit", "FuzzyEq", "Angle", "Max", "Min", "Abs", "Ceil", "Floor",
    "Sign", "ToObjectSpace", "ToWorldSpace", "PointToObjectSpace", "PointToWorldSpace",
    "VectorToObjectSpace", "VectorToWorldSpace", "Inverse", "GetComponents", "ToEulerAnglesXYZ",
    "ToEulerAnglesYXZ", "ToAxisAngle", "ToOrientation", "Orthonormalize", "ToHSV", "ToHex",
];

const CHILD_LOOKUP_METHODS: &[&str] = &["FindFirstChild", "WaitForChild"];

fn note_method_usage(method_call: &MethodCall, usage: &mut FxHashMap<usize, LocalUsage>) {
    let method = method_call.method.as_str();
    if let RValue::Local(local) = &*method_call.value {
        if INSTANCE_METHODS.contains(&method) {
            usage
                .entry(local_ptr(local))
                .or_default()
                .instance_method_seen = true;
        }
        if STRING_METHODS.contains(&method) {
            usage
                .entry(local_ptr(local))
                .or_default()
                .string_method_seen = true;
        }
        if !INSTANCE_METHODS.contains(&method)
            && !STRING_METHODS.contains(&method)
            && !VALUE_TYPE_METHODS.contains(&method)
        {
            usage
                .entry(local_ptr(local))
                .or_default()
                .custom_method_seen = true;
        }
    }
    if matches!(method, "Connect" | "Once" | "ConnectParallel")
        && let Some(RValue::Local(callback)) = method_call.arguments.first()
        && let RValue::Index(event) = &*method_call.value
        && let Some(event) = index_key(event)
    {
        let name = format!("on{}", capitalize_first(event));
        if let Some(name) = sanitize_preserve(&name) {
            note_callback_name(callback, name, usage);
        }
    }
    note_method_arg_usage(method_call, usage);
}

fn note_method_arg_usage(method_call: &MethodCall, usage: &mut FxHashMap<usize, LocalUsage>) {
    let method = method_call.method.as_str();
    let args = &method_call.arguments;
    if method == "rep" && string_literal(&method_call.value).is_some()
        && let Some(count) = args.first().and_then(|value| count_role_source(value, 0))
    {
        usage.entry(count).or_default().repetition_count = true;
    }
    if CHILD_LOOKUP_METHODS.contains(&method)
        && let Some(RValue::Local(arg)) = args.first()
    {
        note_api_slot(arg, "childName", usage);
    }
    if method == "GetAttribute"
        && args.len() == 1
        && let Some(RValue::Local(arg)) = args.first()
    {
        note_api_slot(arg, "attributeName", usage);
    }
    let first_slot = match method {
        "FireClient" | "InvokeClient" => Some("player"),
        "GetPlayerFromCharacter" => Some("character"),
        "IsDescendantOf" => Some("ancestor"),
        "IsAncestorOf" => Some("descendant"),
        "LoadAnimation" => Some("animation"),
        "PivotTo" | "SetPrimaryPartCFrame" => Some("cframe"),
        "MoveTo" => Some("position"),
        "IsA" | "FindFirstChildOfClass" | "FindFirstChildWhichIsA" | "FindFirstAncestorOfClass"
        | "FindFirstAncestorWhichIsA" => Some("className"),
        "GetPropertyChangedSignal" => Some("propertyName"),
        "FindFirstAncestor" => Some("ancestorName"),
        "GetService" => Some("serviceName"),
        "JSONDecode" => Some("json"),
        "HasTag" | "AddTag" | "RemoveTag" if args.len() == 1 => Some("tag"),
        "GetTagged" => Some("tag"),
        _ => None,
    };
    if let Some(slot) = first_slot
        && let Some(RValue::Local(arg)) = args.first()
    {
        note_api_slot(arg, slot, usage);
    }
    let receiver_tweens = match method_call.value.as_ref() {
        RValue::Local(receiver) => current_name(receiver)
            .or_else(|| usage.get(&local_ptr(receiver)).and_then(|entry| entry.assignment_name.clone()))
            .is_some_and(|name| name.contains("Tween")),
        RValue::Global(global) => global.0.windows(5).any(|window| window == b"Tween"),
        _ => false,
    };
    let slots: &[&str] = match method {
        "Raycast" => &["origin", "direction", "raycastParams"],
        "Create" if args.len() == 3 && receiver_tweens => &["instance", "tweenInfo", "goal"],
        "BulkMoveTo" => &["parts", "cframes"],
        _ => &[],
    };
    for (argument, slot) in args.iter().zip(slots) {
        if let RValue::Local(arg) = argument {
            note_api_slot(arg, slot, usage);
        }
    }
    if matches!(method, "HasTag" | "AddTag" | "RemoveTag") && args.len() == 2 {
        if let Some(RValue::Local(arg)) = args.first() {
            note_api_slot(arg, "instance", usage);
        }
        if let Some(RValue::Local(arg)) = args.get(1) {
            note_api_slot(arg, "tag", usage);
        }
    }
    if method == "SetAttribute"
        && let Some(key) = args.first().and_then(string_literal)
        && let Some(RValue::Local(arg)) = args.get(1)
    {
        let entry = usage.entry(local_ptr(arg)).or_default();
        match &entry.attr_key {
            None => entry.attr_key = Some(key.to_string()),
            Some(existing) if existing != key => entry.attr_key_conflict = true,
            _ => {}
        }
    }
}

fn note_api_slot(arg: &RcLocal, slot: &'static str, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(arg)).or_default();
    match entry.api_slot {
        None => entry.api_slot = Some(slot),
        Some(existing) if existing != slot => entry.api_slot_conflict = true,
        _ => {}
    }
}

fn count_role_source(value: &RValue, depth: usize) -> Option<usize> {
    if depth >= 8 { return None; }
    match value {
        RValue::Local(local) => Some(local_ptr(local)),
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::Add | BinaryOperation::Sub | BinaryOperation::Or)
                && matches!(&*binary.right, RValue::Literal(Literal::Number(n)) if n.is_finite()) =>
            count_role_source(&binary.left, depth + 1),
        _ => None,
    }
}

fn size_role_source(value: &RValue, depth: usize) -> Option<usize> {
    if depth >= 8 { return None; }
    match value {
        RValue::Local(local) => Some(local_ptr(local)),
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::Add | BinaryOperation::Sub | BinaryOperation::Or
                | BinaryOperation::Mul | BinaryOperation::Div | BinaryOperation::IDiv)
                && matches!(&*binary.right, RValue::Literal(Literal::Number(n)) if n.is_finite() && *n > 0.0) =>
            size_role_source(&binary.left, depth + 1),
        _ => None,
    }
}

#[derive(Default, Clone)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum Agreed {
    #[default]
    Unseen,
    Name(String),
    Conflict,
}

impl Agreed {
    fn note(&mut self, name: Option<String>) {
        *self = match (std::mem::take(self), name) {
            (Self::Unseen, Some(name)) => Self::Name(name),
            (Self::Name(seen), Some(name)) if seen == name => Self::Name(seen),
            _ => Self::Conflict,
        };
    }

    fn name(&self) -> Option<&str> {
        match self {
            Self::Name(name) => Some(name),
            _ => None,
        }
    }
}

fn set_name(function: &str) -> Option<String> {
    let name = function.strip_prefix("Set").or_else(|| function.strip_prefix("set"))?;
    (name.starts_with(|c: char| c.is_ascii_uppercase()) && crate::valid_source_name(name)).then(|| lower_first(name))
}

fn checked_name(message: &str) -> Option<String> {
    let (complaint, name) = message.split_once(' ')?;
    (matches!(complaint, "Bad" | "No" | "Missing" | "Invalid") && crate::valid_source_name(name)).then(|| lower_first(name))
}

fn checked_local(condition: &RValue) -> Option<&RcLocal> {
    fn visit<'a>(value: &'a RValue, found: &mut Option<&'a RcLocal>) -> bool {
        match value {
            RValue::Local(local) => found.replace(local).is_none_or(|previous| previous == local),
            RValue::Call(call) | RValue::Select(Select::Call(call)) => call.arguments.iter().all(|argument| visit(argument, found)),
            RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
                visit(&call.value, found) && call.arguments.iter().all(|argument| visit(argument, found))
            }
            RValue::Unary(unary) => visit(&unary.value, found),
            RValue::Binary(binary) => visit(&binary.left, found) && visit(&binary.right, found),
            RValue::Index(index) => visit(&index.left, found) && visit(&index.right, found),
            RValue::Literal(_) | RValue::Global(_) => true,
            _ => false,
        }
    }
    let mut found = None;
    visit(condition, &mut found).then_some(found).flatten()
}

fn asserted_local(value: &RValue) -> Option<&RcLocal> {
    match value {
        RValue::Local(local) => Some(local),
        RValue::Call(call) | RValue::Select(Select::Call(call)) if global_name(&call.value) == Some("assert") => {
            call.arguments.first().and_then(RValue::as_local)
        }
        _ => None,
    }
}

fn pascal_name(name: &str) -> Option<&str> {
    (crate::valid_source_name(name) && name.len() >= 2 && name.starts_with(|c: char| c.is_ascii_uppercase())
        && name.contains(|c: char| c.is_ascii_lowercase())).then_some(name)
}

fn metatable_name(value: &RValue) -> Option<String> {
    let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else { return None };
    let Some(RValue::Table(metatable)) = call.arguments.get(1).filter(|_| global_name(&call.value) == Some("setmetatable")) else { return None };
    let text = metatable.0.iter().find(|(key, _)| key.as_ref().and_then(string_literal) == Some("__tostring")).map(|(_, value)| value);
    let Some(RValue::Closure(text)) = text else { return None };
    let function = text.function.lock();
    let [Statement::Return(ret)] = function.body.0.as_slice() else { return None };
    let [name] = ret.values.as_slice() else { return None };
    string_literal(name).and_then(pascal_name).map(str::to_string)
}

fn note_object_name(key: &RValue, value: Option<&RValue>, entry: &mut LocalUsage) {
    if string_literal(key) == Some("ClassName") {
        entry.class_name.note(value.and_then(string_literal).and_then(pascal_name).map(str::to_string));
    }
    if string_literal(key) == Some("Name") {
        match value.and_then(string_literal).and_then(sanitize) {
            Some(name) => match &entry.object_name {
                None => entry.object_name = Some(name),
                Some(previous) if previous != &name => entry.object_name_conflict = true,
                _ => {}
            },
            None => entry.object_name_conflict = true,
        }
    } else if !matches!(key, RValue::Literal(_)) {
        entry.object_name_conflict = true;
    }
}

fn note_field_store(lvalue: &LValue, rvalue: Option<&RValue>, usage: &mut FxHashMap<usize, LocalUsage>) {
    let LValue::Index(index) = lvalue else {
        return;
    };
    if let RValue::Local(object) = &*index.left {
        note_object_name(&index.right, rvalue, usage.entry(local_ptr(object)).or_default());
    }
    let Some(key) = string_literal(&index.right) else {
        return;
    };
    let Some(local) = rvalue.and_then(field_parameter) else {
        return;
    };
    note_parameter_key(local, key, usage);
}

fn field_parameter(value: &RValue) -> Option<&RcLocal> {
    if let RValue::Binary(b) = value
        && b.operation == BinaryOperation::Or
        && matches!(&*b.right, RValue::Literal(_))
    {
        return b.left.as_local();
    }
    asserted_local(value)
}

fn note_parameter_key(local: &RcLocal, key: &str, usage: &mut FxHashMap<usize, LocalUsage>) {
    let entry = usage.entry(local_ptr(local)).or_default();
    match &entry.field_store_key {
        None => entry.field_store_key = Some(key.to_string()),
        Some(existing) if existing != key => entry.field_store_conflict = true,
        _ => {}
    }
}

fn note_or_default(binary: &Binary, usage: &mut FxHashMap<usize, LocalUsage>) {
    if binary.operation != BinaryOperation::Or {
        return;
    }
    let RValue::Local(local) = &*binary.left else {
        return;
    };
    let tag = match &*binary.right {
        RValue::Literal(Literal::Number(_)) => "number",
        RValue::Literal(Literal::String(_)) => "string",
        RValue::Table(table) if table.0.is_empty() => "table",
        _ => return,
    };
    let entry = usage.entry(local_ptr(local)).or_default();
    match entry.or_default_type {
        None => entry.or_default_type = Some(tag),
        Some(existing) if existing != tag => entry.or_default_conflict = true,
        _ => {}
    }
}

fn note_type_guard(binary: &Binary, usage: &mut FxHashMap<usize, LocalUsage>) {
    if !matches!(
        binary.operation,
        BinaryOperation::Equal | BinaryOperation::NotEqual
    ) {
        return;
    }
    let Some((local, type_name)) = type_guard_parts(binary) else {
        return;
    };
    let tag = type_tag(type_name);
    if tag == "nil" { return; }
    let entry = usage.entry(local_ptr(local)).or_default();
    entry.typeof_non_callable |= !matches!(tag, "function" | "table");
    match entry.typeof_type {
        None => entry.typeof_type = Some(tag),
        Some(existing) if existing != tag => entry.typeof_conflict = true,
        _ => {}
    }
}

fn is_props_special_key(key: &RValue, aliases: &FxHashMap<usize, String>) -> bool {
    const KEY_LOCALS: &[&str] = &["Children"];
    const KEY_CALLS: &[&str] = &[
        "OnEvent", "OnChange", "Out", "Ref", "Attribute", "AttributeChange", "AttributeOut",
    ];
    let local_key = |local: &RcLocal| aliases.get(&local_ptr(local)).cloned();
    match key {
        RValue::Local(local) => local_key(local).is_some_and(|name| KEY_LOCALS.contains(&name.as_str())),
        RValue::Index(index) => index_key(index).is_some_and(|name| KEY_LOCALS.contains(&name)),
        RValue::Call(call) | RValue::Select(Select::Call(call)) => match &*call.value {
            RValue::Local(local) => {
                local_key(local).is_some_and(|name| KEY_CALLS.contains(&name.as_str()))
            }
            RValue::Index(index) => index_key(index).is_some_and(|name| KEY_CALLS.contains(&name)),
            _ => false,
        },
        _ => false,
    }
}

fn gather_usage(
    block: &mut Block,
    in_loop: bool,
    aliases: &FxHashSet<usize>,
    field_aliases: &FxHashMap<usize, String>,
    callee_aliases: &FxHashMap<usize, RValue>,
    usage: &mut FxHashMap<usize, LocalUsage>,
) {
    let mut context = UsageContext {
        aliases,
        field_aliases,
        callee_aliases,
        counters: Vec::new(),
    };
    gather_usage_in(block, in_loop, &mut context, usage);
}

struct UsageContext<'a> {
    aliases: &'a FxHashSet<usize>,
    field_aliases: &'a FxHashMap<usize, String>,
    callee_aliases: &'a FxHashMap<usize, RValue>,
    counters: Vec<usize>,
}

fn note_dispatch(node: &crate::If, usage: &mut FxHashMap<usize, LocalUsage>) {
    let RValue::Binary(test) = &node.condition else {
        return;
    };
    let arm = match test.operation {
        BinaryOperation::Equal => &node.then_block,
        BinaryOperation::NotEqual => &node.else_block,
        _ => return,
    };
    let (key, label) = match (&*test.left, &*test.right) {
        (RValue::Local(key), value) | (value, RValue::Local(key)) => (key, value),
        _ => return,
    };
    let Some(label) = string_literal(label) else {
        return;
    };
    let tag = usage.entry(local_ptr(key)).or_default();
    tag.tested_labels = tag.tested_labels.saturating_add(1);
    let arm = arm.lock();
    let [Statement::Return(ret)] = &arm[..] else {
        return;
    };
    let [RValue::Call(call) | RValue::Select(Select::Call(call))] = &ret.values[..] else {
        return;
    };
    let RValue::Local(callee) = &*call.value else {
        return;
    };
    if callee == key {
        return;
    }
    let selector = usage.entry(local_ptr(key)).or_default();
    selector.dispatch_arms = selector.dispatch_arms.saturating_add(1);
    let handler = usage.entry(local_ptr(callee)).or_default();
    handler
        .dispatch_name
        .note((label.len() <= 32 && crate::valid_source_name(label)).then(|| label.to_owned()));
}

fn gather_usage_in(
    block: &mut Block,
    in_loop: bool,
    context: &mut UsageContext<'_>,
    usage: &mut FxHashMap<usize, LocalUsage>,
) {
    let aliases = context.aliases;
    for statement in &mut block.0 {
        let mut functions = Vec::new();
        statement.post_traverse_values(&mut |value| -> Option<()> {
            #[cfg(test)]
            preparation_tests::FUSED_USAGE_VALUES.with(|count| count.set(count.get() + 1));
            match value {
                Either::Right(RValue::Closure(closure)) => functions.push(closure.function.clone()),
                Either::Right(RValue::Index(index)) => {
                    if let RValue::Local(key) = &*index.right {
                        usage.entry(local_ptr(key)).or_default().used_as_key = true;
                    }
                    if let RValue::Local(local) = &*index.left {
                        let entry = usage.entry(local_ptr(local)).or_default();
                        match string_literal(&index.right) {
                            Some(key) => {
                                if !entry.string_fields_read.contains(key) {
                                    entry.string_fields_read.insert(key.to_string());
                                }
                            }
                            None => {
                                if !matches!(&*index.right, RValue::Unary(u) if u.operation == UnaryOperation::Length) {
                                    entry.reads_by_index = true;
                                }
                                entry.dynamic_indexed = true;
                                let numeric_key = match &*index.right {
                                    RValue::Literal(Literal::Number(_)) => true,
                                    RValue::Local(key) => context.counters.contains(&local_ptr(key)),
                                    _ => false,
                                };
                                if numeric_key {
                                    entry.numeric_indexed = true;
                                }
                                if is_props_special_key(&index.right, context.field_aliases) {
                                    entry.props_key_indexed = true;
                                }
                            }
                        }
                    }
                }
                Either::Right(RValue::Unary(unary)) => {
                    if unary.operation == UnaryOperation::Length
                        && let RValue::Local(local) = &*unary.value
                    {
                        usage.entry(local_ptr(local)).or_default().length_taken = true;
                    }
                }
                Either::Left(crate::LValue::Index(index)) => {
                    if let RValue::Local(key) = &*index.right {
                        usage.entry(local_ptr(key)).or_default().used_as_key = true;
                    }
                    if let RValue::Local(local) = &*index.left {
                        let entry = usage.entry(local_ptr(local)).or_default();
                        match string_literal(&index.right) {
                            Some(_) => entry.field_written = true,
                            None => {
                                entry.dynamic_indexed = true;
                                if matches!(&*index.right, RValue::Literal(Literal::Number(_)))
                                    || matches!(&*index.right, RValue::Local(key) if context.counters.contains(&local_ptr(key)))
                                {
                                    entry.numeric_indexed = true;
                                }
                            }
                        }
                    }
                }
                Either::Right(RValue::Call(call))
                | Either::Right(RValue::Select(Select::Call(call))) => {
                    note_call_usage(call, in_loop, aliases, context.callee_aliases, usage)
                }
                Either::Right(RValue::Table(table)) => {
                    for (key, val) in &table.0 {
                        if let Some(key) = key.as_ref().and_then(string_literal)
                            && matches!(val, RValue::Binary(_))
                            && let Some(local) = field_parameter(val)
                        {
                            note_parameter_key(local, key, usage);
                        }
                        if let (Some(key), RValue::Local(local)) = (key.as_ref(), val)
                            && let Some(key) = string_literal(key)
                            && is_callback_key(key)
                        {
                            note_callback_name(local, key.to_string(), usage);
                        }
                    }
                }
                Either::Right(RValue::MethodCall(method_call))
                | Either::Right(RValue::Select(Select::MethodCall(method_call))) => {
                    note_method_usage(method_call, usage);
                }
                Either::Right(RValue::Binary(binary)) => {
                    note_type_guard(binary, usage);
                    note_or_default(binary, usage);
                    note_elapsed_clock_base(binary, usage);
                }
                _ => {}
            }
            None
        });

        match &*statement {
            Statement::Call(call) => note_call_usage(call, in_loop, aliases, context.callee_aliases, usage),
            Statement::MethodCall(method_call) => note_method_usage(method_call, usage),
            Statement::Assign(assign) => {
                note_field_declaration(assign, usage);
                for (index, lvalue) in assign.left.iter().enumerate() {
                    let rvalue = assign.right.get(index);
                    note_field_store(lvalue, rvalue, usage);
                    let Some(rvalue) = rvalue else { continue; };
                    if let LValue::Local(local) = lvalue {
                        note_local_write(local, rvalue, context.callee_aliases, usage);
                    }
                    if let crate::LValue::Index(index) = lvalue
                        && let RValue::Local(local) = &*index.left
                    {
                        if string_literal(&index.right).is_none() {
                            note_collection_fill(local, rvalue, usage);
                            note_map_key(local, &index.right, usage);
                        } else {
                            usage.entry(local_ptr(local)).or_default().other_fill = true;
                        }
                        let create_element = is_create_element_call(rvalue, aliases);
                        let entry = usage.entry(local_ptr(local)).or_default();
                        if in_loop {
                            entry.keyed_assign_in_loop = true;
                        }
                        if create_element {
                            entry.create_element_fill_count += 1;
                            if in_loop {
                                entry.create_element_fill_in_loop = true;
                            }
                        }
                    }
                }
                if assign
                    .right
                    .last()
                    .is_some_and(|value| matches!(value, RValue::Select(_) | RValue::VarArg(_)))
                {
                    for lvalue in assign.left.iter().skip(assign.right.len()) {
                        if let LValue::Local(local) = lvalue {
                            note_unknown_local_write(local, usage);
                        }
                    }
                }
            }
            Statement::Return(ret) => {
                for value in &ret.values {
                    let value = match value {
                        RValue::Binary(Binary { left: box RValue::MethodCall(call) | box RValue::Select(Select::MethodCall(call)),
                            right, operation: BinaryOperation::Or, .. }) if call.value == *right => &**right,
                        value => value,
                    };
                    if let RValue::Local(local) = value {
                        usage.entry(local_ptr(local)).or_default().returned = true;
                    }
                }
            }
            Statement::GenericFor(generic_for) => {
                for rvalue in &generic_for.right {
                    if let RValue::Local(local) = unwrap_iter_arg(rvalue, context.callee_aliases) {
                        usage.entry(local_ptr(local)).or_default().iterated = true;
                    }
                }
            }
            Statement::If(node) => {
                note_dispatch(node, usage);
                if let RValue::Local(local) = &node.condition {
                    usage.entry(local_ptr(local)).or_default().boolean_guarded = true;
                }
            }
            Statement::While(node) => {
                if let RValue::Local(local) = &node.condition {
                    usage.entry(local_ptr(local)).or_default().boolean_guarded = true;
                }
            }
            Statement::Repeat(node) => {
                if let RValue::Local(local) = &node.condition {
                    usage.entry(local_ptr(local)).or_default().boolean_guarded = true;
                }
            }
            _ => {}
        }

        for function in functions {
            let mut function = function.lock();
            for parameter in &function.parameters {
                usage.entry(local_ptr(parameter)).or_default().incoming_parameter = true;
            }
            gather_usage_in(&mut function.body, false, context, usage);
        }
        match &*statement {
            Statement::If(r#if) => {
                gather_usage_in(&mut r#if.then_block.lock(), in_loop, context, usage);
                gather_usage_in(&mut r#if.else_block.lock(), in_loop, context, usage);
            }
            Statement::While(r#while) => {
                gather_usage_in(&mut r#while.block.lock(), true, context, usage)
            }
            Statement::Repeat(repeat) => {
                gather_usage_in(&mut repeat.block.lock(), true, context, usage)
            }
            Statement::NumericFor(numeric_for) => {
                context.counters.push(local_ptr(&numeric_for.counter));
                gather_usage_in(&mut numeric_for.block.lock(), true, context, usage);
                context.counters.pop();
            }
            Statement::GenericFor(generic_for) => {
                gather_usage_in(&mut generic_for.block.lock(), true, context, usage)
            }
            _ => {}
        }
    }
}

fn empty_decl_local(statement: &Statement) -> Option<RcLocal> {
    let Statement::Assign(assign) = statement else {
        return None;
    };
    if !assign.prefix || assign.parallel || assign.left.len() != 1 {
        return None;
    }
    if !(assign.right.is_empty()
        || matches!(assign.right.as_slice(), [RValue::Literal(Literal::Nil)]))
    {
        return None;
    }
    assign.left[0].as_local().cloned()
}

fn arm_assigns_only(block: &Block, local: &RcLocal) -> bool {
    let [Statement::Assign(assign)] = block.0.as_slice() else {
        return false;
    };
    !assign.prefix
        && !assign.parallel
        && assign.left.len() == 1
        && assign.right.len() == 1
        && assign.left[0].as_local() == Some(local)
}

#[cfg(test)]
fn collect_collapse_candidates(block: &mut Block, out: &mut FxHashSet<usize>) {
    let len = block.0.len();
    for i in 0..len {
        if i + 2 < len
            && let Some(local) = empty_decl_local(&block.0[i])
            && let Statement::If(r#if) = &block.0[i + 1]
            && arm_assigns_only(&r#if.then_block.lock(), &local)
            && arm_assigns_only(&r#if.else_block.lock(), &local)
            && block.0[i + 2].values_read().iter().any(|r| **r == local)
        {
            out.insert(local_ptr(&local));
        }
    }
    for statement in &mut block.0 {
        let mut functions = Vec::new();
        statement.post_traverse_values(&mut |value| -> Option<()> {
            if let Either::Right(RValue::Closure(closure)) = value {
                functions.push(closure.function.clone());
            }
            None
        });
        for function in functions {
            collect_collapse_candidates(&mut function.lock().body, out);
        }
        match statement {
            Statement::If(r#if) => {
                collect_collapse_candidates(&mut r#if.then_block.lock(), out);
                collect_collapse_candidates(&mut r#if.else_block.lock(), out);
            }
            Statement::While(r#while) => {
                collect_collapse_candidates(&mut r#while.block.lock(), out)
            }
            Statement::Repeat(repeat) => collect_collapse_candidates(&mut repeat.block.lock(), out),
            Statement::NumericFor(nf) => collect_collapse_candidates(&mut nf.block.lock(), out),
            Statement::GenericFor(gf) => collect_collapse_candidates(&mut gf.block.lock(), out),
            _ => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParameterIdentity { ptr: usize, stable_id: u64 }
impl ParameterIdentity {
    fn of(local: &RcLocal) -> Self { Self { ptr: local_ptr(local), stable_id: local.stable_id() } }
}
type FunctionDefinitions = FxHashMap<usize, Vec<ParameterIdentity>>;

type Methods = FxHashMap<Vec<u8>, Option<Vec<ParameterIdentity>>>;

fn define_method(methods: &mut Methods, key: &RValue, value: &RValue) {
    if let (RValue::Literal(Literal::String(name)), RValue::Closure(closure)) = (key, value) {
        let parameters = closure.function.lock().parameters.iter().map(ParameterIdentity::of).collect();
        methods.entry(name.clone()).and_modify(|known| *known = None).or_insert(Some(parameters));
    }
}

#[derive(Clone, Copy)]
struct PreparationDomains { usage: bool, reads: bool, definitions: bool }

#[derive(Default)]
struct NamingPreparation {
    create_element_aliases: FxHashSet<usize>,
    collapse_candidates: FxHashSet<usize>,
    class_signal_locals: FxHashSet<usize>,
    field_aliases: FxHashMap<usize, String>,
    callee_aliases: FxHashMap<usize, RValue>,
    counts: FxHashMap<usize, Usage>,
    identities: Option<FxHashMap<usize, u64>>,
    definitions: FunctionDefinitions,
    invalid_definitions: FxHashSet<usize>,
    creating: Option<FxHashSet<usize>>,
    rebuilt: Option<bool>,
    methods: Option<Methods>,
    created: bool,
}

impl NamingPreparation {
    #[cfg(test)]
    fn collect(block: &Block) -> Self { Self::for_naming(block, false) }

    fn for_naming(block: &Block, collect_evidence: bool) -> Self {
        let mut result = Self { identities: collect_evidence.then(FxHashMap::default), creating: Some(FxHashSet::default()),
            rebuilt: Some(false), methods: crate::functions::unshared(block).then(Methods::default), ..Self::default() };
        result.block(block, PreparationDomains { usage: true, reads: true, definitions: true });
        result.definitions.retain(|binder, _| !result.invalid_definitions.contains(binder));
        result.invalid_definitions = FxHashSet::default();
        result
    }

    fn usage(&mut self, local: &RcLocal) -> &mut Usage {
        let ptr = local_ptr(local);
        if let Some(identities) = &mut self.identities { identities.entry(ptr).or_insert(local.stable_id()); }
        self.counts.entry(ptr).or_default()
    }

    fn call(&mut self, call: &Call) {
        if call.rebuilt.is_some() { self.rebuilt = Some(true); }
        if global_name(&call.value) == Some("setmetatable")
            && let Some(RValue::Local(meta)) = call.arguments.get(1) {
            self.class_signal_locals.insert(local_ptr(meta));
        }
    }

    fn method(&mut self, call: &MethodCall) {
        if let RValue::Local(receiver) = &*call.value { self.class_signal_locals.insert(local_ptr(receiver)); }
    }

    fn expression(&mut self, value: &RValue, domains: PreparationDomains) {
        #[cfg(test)]
        preparation_tests::FUSED_EXPRESSIONS.with(|count| count.set(count.get() + 1));
        match value {
            RValue::Local(local) if domains.usage && domains.reads => self.usage(local).reads += 1,
            RValue::Closure(closure) => {
                self.created = true;
                if domains.usage {
                    for upvalue in &closure.upvalues {
                        let (crate::Upvalue::Copy(local) | crate::Upvalue::Ref(local)) = upvalue;
                        let usage = self.usage(local);
                        usage.reads += usize::from(domains.reads);
                        usage.captured = true;
                    }
                }
                self.block(&closure.function.lock().body, domains);
            }
            RValue::Call(call) | RValue::Select(Select::Call(call)) => self.call(call),
            RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => self.method(call),
            RValue::Table(table) => if let Some(methods) = &mut self.methods {
                for (key, value) in &table.0 {
                    if let Some(key) = key { define_method(methods, key, value); }
                }
            },
            _ => {}
        }
        value.visit_rvalues(&mut |child| { self.expression(child, domains); true });
    }

    fn definitions(&mut self, assign: &crate::Assign) {
        let multi_tail = assign.right.last().is_some_and(|value| matches!(value, RValue::Select(_) | RValue::VarArg(_)));
        for (index, left) in assign.left.iter().enumerate() {
            let LValue::Local(binder) = left else { continue; };
            let ptr = local_ptr(binder);
            match assign.right.get(index) {
                Some(RValue::Closure(closure)) => {
                    let parameters = closure.function.lock().parameters.iter().map(ParameterIdentity::of).collect();
                    if self.definitions.insert(ptr, parameters).is_some() { self.invalid_definitions.insert(ptr); }
                }
                Some(RValue::Literal(Literal::Nil)) if assign.prefix => {}
                None if assign.prefix && !multi_tail => {}
                _ => { self.invalid_definitions.insert(ptr); }
            }
        }
    }

    fn block(&mut self, block: &Block, domains: PreparationDomains) {
        #[cfg(test)]
        preparation_tests::FUSED_STATEMENTS.with(|count| count.set(count.get() + block.len()));
        for window in block.windows(3) {
            if let Some(local) = empty_decl_local(&window[0])
                && let Statement::If(branch) = &window[1]
                && arm_assigns_only(&branch.then_block.lock(), &local)
                && arm_assigns_only(&branch.else_block.lock(), &local)
                && window[2].any_local_read(&mut |read| read == &local) {
                self.collapse_candidates.insert(local_ptr(&local));
            }
        }
        for statement in block.iter() {
            let marker = matches!(statement, Statement::NumForInit(_) | Statement::NumForNext(_)
                | Statement::GenericForInit(_) | Statement::GenericForNext(_));
            let reads = !marker && !matches!(statement, Statement::SetList(_));
            if domains.usage {
                if !reads {
                    statement.visit_local_reads(&mut |local| { self.usage(local).reads += 1; true });
                }
                statement.visit_local_writes(&mut |local| { self.usage(local).writes += 1; true });
            }
            if let Statement::Assign(assign) = statement {
                if domains.definitions { self.definitions(assign); }
                if let Some(methods) = &mut self.methods {
                    for (left, right) in assign.left.iter().zip(&assign.right) {
                        if let LValue::Index(index) = left { define_method(methods, &index.right, right); }
                    }
                }
                if assign.prefix {
                    for (left, right) in assign.left.iter().zip(&assign.right) {
                        if domains.usage && let LValue::Local(local) = left && let Some(callee) = alias_callee(right) {
                            self.callee_aliases.insert(local_ptr(local), callee);
                        }
                        if let LValue::Local(local) = left && let RValue::Index(index) = right {
                            if domains.usage && let Some(key) = index_key(index) {
                                self.field_aliases.insert(local_ptr(local), key.to_string());
                            }
                            if index_key(index) == Some("createElement") {
                                self.create_element_aliases.insert(local_ptr(local));
                            }
                        }
                    }
                }
            }
            match statement {
                Statement::Call(call) => self.call(call),
                Statement::MethodCall(call) => self.method(call),
                _ => {}
            }
            let created = std::mem::take(&mut self.created);
            let rhs_domains = PreparationDomains { usage: domains.usage, reads, definitions: domains.definitions && !marker };
            if let Statement::NumForNext(next) = statement {
                self.expression(&next.counter.1, rhs_domains);
                self.expression(&next.limit, rhs_domains);
                self.expression(&next.step, rhs_domains);
            } else {
                statement.visit_rvalues(&mut |right| { self.expression(right, rhs_domains); true });
            }
            let lhs_domains = PreparationDomains { usage: domains.usage, reads,
                definitions: domains.definitions && matches!(statement, Statement::Assign(_)) };
            statement.visit_lvalues(&mut |left| {
                left.visit_rvalues(&mut |value| { self.expression(value, lhs_domains); true });
                true
            });
            if std::mem::replace(&mut self.created, created) && let Some(creating) = &mut self.creating {
                creating.insert(std::ptr::from_ref(statement).addr());
            }
            match statement {
                Statement::If(node) => {
                    self.block(&node.then_block.lock(), domains);
                    self.block(&node.else_block.lock(), domains);
                }
                Statement::While(node) => self.block(&node.block.lock(), domains),
                Statement::Repeat(node) => self.block(&node.block.lock(), domains),
                Statement::NumericFor(node) => self.block(&node.block.lock(), domains),
                Statement::GenericFor(node) => self.block(&node.block.lock(), domains),
                _ => {}
            }
        }
    }
}

fn rewind_scope_suffixes(cursors: &mut FxHashMap<String, usize>, released: &str) {
    let bytes = released.as_bytes();
    let mut split = bytes.len();
    while split > 0 && bytes[split - 1].is_ascii_digit() {
        split -= 1;
        if bytes[split] != b'0'
            && let Ok(suffix) = released[split..].parse::<usize>()
            && suffix >= 2
        {
            let base = match released[..split].strip_suffix('_') {
                Some(base) if base.ends_with(|c: char| c.is_ascii_digit()) => base,
                _ => &released[..split],
            };
            if let Some(cursor) = cursors.get_mut(base) {
                *cursor = (*cursor).min(suffix);
            }
        }
    }
}

struct Namer {
    creating: Option<FxHashSet<usize>>,
    rename: bool,
    dont_reuse_var: bool,
    vector_global: &'static str,
    module_hint: Option<String>,
    reserved: FxHashSet<String>,
    used_file_names: FxHashSet<String>,
    next_file_suffix: FxHashMap<String, usize>,
    next_scope_suffix: FxHashMap<String, usize>,
    hints: FxHashMap<usize, Hint>,
    evidence: Option<crate::naming_evidence::Collector>,
    evidence_rule: &'static str,
    context_hints: FxHashMap<usize, String>,
    isa_families: FxHashMap<usize, String>,
    isa_conflicts: FxHashSet<usize>,
    isa_derived_hints: FxHashMap<usize, String>,
    instance_assignment_hints: FxHashMap<usize, String>,
    instance_assignment_conflicts: FxHashSet<usize>,
    module_table_locals: FxHashSet<usize>,
    loaded: FxHashSet<usize>,
    named: FxHashSet<usize>,
    closure_locals: FxHashSet<usize>,
    usage: FxHashMap<usize, LocalUsage>,
    create_element_aliases: FxHashSet<usize>,
    callee_aliases: FxHashMap<usize, RValue>,
    counts: FxHashMap<usize, Usage>,
    movable_temp_locals: FxHashSet<usize>,
    receiver_like_depth: usize,
    at_root: bool,
    collapse_candidates: FxHashSet<usize>,
    root_spellings: FxHashMap<usize, (String, String)>,
    class_signal_locals: FxHashSet<usize>,
}

struct ParamConsensus {
    calls: usize,
    names: Vec<Option<Hint>>,
    valid: Vec<bool>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ReusePolicy {
    FileUnique,
    LoopReusable,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum UnusedSpelling {
    Underscore,
    Hinted,
    SourceSpelled,
}

impl Namer {
    fn is_collapse_candidate(&self, ptr: usize) -> bool {
        self.collapse_candidates.contains(&ptr)
            && self
                .counts
                .get(&ptr)
                .is_some_and(|u| u.reads == 1 && u.writes == 3 && !u.captured)
    }

    #[track_caller]
    fn set_hint_ptr(&mut self, ptr: usize, name: String, score: u8) {
        self.set_hint_ptr_with_role(ptr, name, score, NameRole::Noun);
    }

    #[track_caller]
    fn set_hint_ptr_with_role(&mut self, ptr: usize, name: String, score: u8, role: NameRole) {
        if let Some(evidence) = &mut self.evidence {
            evidence.record(ptr, &name, score, self.evidence_rule, std::panic::Location::caller());
        }
        let replace = match self.hints.get(&ptr) {
            Some(existing) => (crate::NameTier::from_priority(score), score)
                > (crate::NameTier::from_priority(existing.score), existing.score),
            None => true,
        };
        if replace {
            self.hints.insert(ptr, Hint { name, score, role });
        }
    }

    #[track_caller]
    fn set_hint(&mut self, local: &RcLocal, name: String, score: u8) {
        if let Some(evidence) = &mut self.evidence {
            evidence.register(local_ptr(local), local.stable_id());
        }
        self.set_hint_ptr(local_ptr(local), name, score);
    }

    #[track_caller]
    fn set_hint_str(&mut self, local: &RcLocal, name: &'static str, score: u8) {
        self.set_hint(local, name.to_string(), score);
    }

    #[track_caller]
    fn set_context_hint_str(&mut self, local: &RcLocal, name: &'static str, score: u8) {
        self.context_hints
            .insert(local_ptr(local), name.to_string());
        self.set_hint_str(local, name, score);
    }

    #[track_caller]
    fn set_isa_derived_hint(&mut self, local: &RcLocal, name: String, score: u8) {
        let ptr = local_ptr(local);
        self.set_hint_ptr(ptr, name.clone(), score);
        if self
            .hints
            .get(&ptr)
            .is_some_and(|hint| hint.score == score && hint.name == name)
        {
            self.isa_derived_hints.insert(ptr, name);
        }
    }

    fn note_instance_assignment(&mut self, local: &RcLocal, name: String) {
        let ptr = local_ptr(local);
        match self.instance_assignment_hints.get(&ptr) {
            None => {
                self.instance_assignment_hints.insert(ptr, name);
            }
            Some(existing) if existing != &name => {
                self.instance_assignment_conflicts.insert(ptr);
            }
            _ => {}
        }
    }

    fn set_isa_hint(&mut self, local: &RcLocal, class_name: &str) {
        let Some(hint) = class_name_hint(class_name) else {
            return;
        };

        let ptr = local_ptr(local);
        let family = class_hint_family(class_name);
        if self.isa_conflicts.contains(&ptr) {
            return;
        }
        if let Some(existing_family) = self.isa_families.get(&ptr) {
            if existing_family != &family {
                self.isa_conflicts.insert(ptr);
                if let Some(derived) = self.isa_derived_hints.remove(&ptr)
                    && self
                        .hints
                        .get(&ptr)
                        .is_some_and(|hint| hint.score <= 56 && hint.name == derived)
                {
                    self.hints.remove(&ptr);
                    if let Some(evidence) = &mut self.evidence {
                        evidence.invalidate(ptr, "conflicting_IsA_families");
                    }
                }
                if let Some(fallback) = self.context_hints.get(&ptr).cloned() {
                    self.set_hint(local, fallback, 56);
                } else {
                    self.set_hint_str(local, "instance", 41);
                }
                return;
            }
            if self
                .isa_derived_hints
                .get(&ptr)
                .is_some_and(|existing| existing != &hint)
            {
                self.set_isa_derived_hint(local, family.clone(), 56);
                return;
            }
        } else {
            self.isa_families.insert(ptr, family);
        }

        self.set_isa_derived_hint(local, hint, 55);
    }

    fn hint_name(&self, local: &RcLocal) -> Option<&str> {
        self.hints
            .get(&local_ptr(local))
            .map(|hint| hint.name.as_str())
    }

    fn local_known_name(&self, local: &RcLocal) -> Option<String> {
        current_name(local).or_else(|| self.hint_name(local).map(str::to_string))
    }

    fn resolve_fill_source(&self, source: &FillSource) -> Option<Hint> {
        let hint = match source {
            FillSource::Static(hint) => hint.clone(),
            FillSource::Local(ptr) => self.hints.get(ptr)?.clone(),
        };
        (!is_generic_semantic_name(&hint.name)).then_some(hint)
    }

    fn unanimous_fill_name(&self, sources: &FxHashSet<FillSource>) -> Option<Hint> {
        let mut result: Option<Hint> = None;
        for source in sources {
            let hint = self.resolve_fill_source(source)?;
            if hint.role != NameRole::Noun || hint.score <= TYPE_HINT_SCORE { return None; }
            if matches!(hint.name.as_str(), "self" | "object") { return None; }
            match &mut result {
                None => result = Some(hint),
                Some(existing) if existing.name != hint.name => return None,
                Some(existing) => existing.score = existing.score.min(hint.score),
            }
        }
        result
    }

    fn usage_based_hints(&mut self) {
        let mut candidates = Vec::new();
        let ambiguous_instances: Vec<usize> = self
            .instance_assignment_hints
            .keys()
            .copied()
            .filter(|ptr| self.instance_assignment_conflicts.contains(ptr))
            .collect();
        for ptr in ambiguous_instances {
            if self.hints.get(&ptr).is_some_and(|hint| hint.score <= 60) {
                self.hints.remove(&ptr);
                if let Some(evidence) = &mut self.evidence {
                    evidence.invalidate(ptr, "conflicting_Instance_constructors");
                }
            }
        }
        for (&ptr, name) in &self.instance_assignment_hints {
            if !self.instance_assignment_conflicts.contains(&ptr)
                && !self.collapse_candidates.contains(&ptr)
                && !self.movable_temp_locals.contains(&ptr)
                && !self
                    .usage
                    .get(&ptr)
                    .is_some_and(|usage| usage.unknown_value_write || usage.incoming_parameter)
            {
                candidates.push((ptr, name.clone(), 65, "instance_constructor_consensus"));
            }
        }
        for (&ptr, usage) in &self.usage {
            if !usage.object_name_conflict && !self.is_collapse_candidate(ptr)
                && !self.movable_temp_locals.contains(&ptr)
                && let Some(name) = &usage.object_name
            {
                candidates.push((ptr, name.clone(), 75, "literal_object_name"));
            }
            if self.collapse_candidates.contains(&ptr) || self.movable_temp_locals.contains(&ptr) {
                continue;
            }

            if !usage.unknown_semantic_fill
                && let Some(value) = self.unanimous_fill_name(&usage.collection_value_sources)
                && let Some(values) = pluralize(&value.name)
            {
                let key = (!usage.unknown_collection_key)
                    .then(|| self.unanimous_fill_name(&usage.collection_key_sources))
                    .flatten();
                let (name, score) = match key {
                    Some(key) if !name_ends_with_word(&values, &key.name) => {
                        (format!("{values}By{}", capitalize_first(&key.name)), 53.min(value.score).min(key.score))
                    }
                    _ => (values, 52.min(value.score)),
                };
                if let Some(name) = sanitize_preserve(&name) {
                    candidates.push((ptr, name, score, "collection_content_consensus"));
                }
            } else if !usage.unknown_semantic_fill
                && usage.collection_value_sources.iter().any(|source|
                    self.resolve_fill_source(source).is_some_and(|hint| hint.role == NameRole::Description))
            {
                candidates.push((ptr, "values".to_string(), 30, "collection_transform_values"));
            }
            if usage.dispatch_arms >= 2 && usage.incoming_parameter {
                candidates.push((ptr, "action".to_string(), 38, "dispatch_selector"));
            } else if usage.tested_labels >= 3 && usage.indexed_source && !usage.used_as_callee && !usage.dynamic_indexed {
                candidates.push((ptr, "kind".to_string(), 29, "string_discriminant"));
            }
            if usage.used_as_key && usage.counter_updates > 0 && usage.counter_invalid_write
                && !usage.used_as_callee && !usage.dynamic_indexed && !usage.incoming_parameter
            {
                candidates.push((ptr, "index".to_string(), 29, "advancing_key"));
            }
            if usage.closure_assignment && usage.assignment_sources == 1
                && let Some(name) = usage.dispatch_name.name()
                && self.hints.get(&ptr).is_none_or(|h| h.name == "fn")
            {
                candidates.push((ptr, name.to_owned(), 61, "dispatch_arm"));
            }
            if usage.empty_table_writes == 1 && usage.assignment_sources == 1
                && usage.reads_by_index && usage.string_fields_read.is_empty() && !usage.field_written
            {
                if usage.length_taken {
                    candidates.push((ptr, "entries".to_string(), 29, "indexed_sequence"));
                } else if usage.iterated {
                    candidates.push((ptr, "valuesByKey".to_string(), 29, "iterated_map"));
                }
            }
            if usage.counter_updates > 0 && !usage.counter_invalid_write {
                candidates.push((ptr, "count".to_string(), 46, "counter_updates"));
            }
            if usage.accumulator_updates > 0 && !usage.accumulator_invalid_write
                && usage.accumulator_seed.is_none_or(|id| self.usage.get(&id).is_some_and(|src| src.incoming_parameter))
            {
                if let Some(seed) = usage.accumulator_seed {
                    candidates.push((seed, "initial".to_string(), 33, "accumulator_seed"));
                }
                let score = if usage.zero_vector_start { 61 } else { 40 };
                candidates.push((ptr, "total".to_string(), score, "accumulator_updates"));
            }
            if usage.true_fills > 0
                && !usage.other_fill
                && usage.empty_table_writes > 0
                && u32::from(usage.assignment_sources) == usage.empty_table_writes
                && !usage.incoming_parameter
            {
                let key = (!usage.unknown_collection_key)
                    .then(|| self.unanimous_fill_name(&usage.collection_key_sources))
                    .flatten();
                let (name, score) = match key {
                    Some(key) => (format!("{}Set", key.name), 44),
                    None => ("set".to_string(), 34),
                };
                if let Some(name) = sanitize_preserve(&name) {
                    candidates.push((ptr, name, score, "boolean_set"));
                }
            }
            if let Some(kind) = usage.extremum
                && !usage.extremum_invalid_write
                && !usage.incoming_parameter
            {
                let name = match &usage.extremum_noun {
                    Some(noun) if noun.to_ascii_lowercase().starts_with(kind) => noun.clone(),
                    Some(noun) => format!("{kind}{}", capitalize_first(noun)),
                    None => format!("{kind}Value"),
                };
                if let Some(name) = sanitize_preserve(&name) {
                    candidates.push((ptr, name, 44, "running_extremum"));
                }
            }
            if usage.assignment_sources == 1
                && usage.mean_of.and_then(|sum| self.usage.get(&sum))
                    .is_some_and(|sum| sum.accumulator_updates > 0 && !sum.accumulator_invalid_write)
            {
                candidates.push((ptr, "average".to_string(), 45, "mean_of_running_sum"));
            }
            if usage.boolean_writes > 0 && usage.boolean_guarded && !usage.boolean_invalid_write {
                candidates.push((ptr, "flag".to_string(), 38, "boolean_guard"));
            }
            if usage.elapsed_clock_base && usage.clock_writes > 0 && !usage.clock_invalid_write {
                candidates.push((ptr, "lastTime".to_string(), 61, "clock_delta"));
            }
        }
        for (ptr, name, score, reason) in candidates {
            self.evidence_rule = reason;
            self.set_hint_ptr(ptr, name, score);
        }
    }

    fn callable_name(&self, rvalue: &RValue) -> Option<String> {
        callable_static_name(rvalue)
            .map(str::to_string)
            .or_else(|| {
                if let RValue::Local(local) = rvalue {
                    self.local_known_name(local)
                } else {
                    None
                }
            })
    }

    fn is_use_state_call(&self, call: &Call) -> bool {
        self.callable_name(&call.value)
            .is_some_and(|name| name == "useState")
    }

    fn apply_yield_tuple_hints(&mut self, assign: &crate::Assign, call: &Call, start: usize) {
        if assign.left.len() <= start + 1
            || static_callee_of(&call.value) != Some((Some("coroutine"), "yield"))
        {
            return;
        }

        for target in &assign.left[start..] {
            if let Some(local) = target.as_local()
                && self.counts.get(&local_ptr(local)).is_some_and(|usage| usage.writes == 1)
            {
                self.set_hint_str(local, "resumeValue", 35);
            }
        }
    }

    fn apply_pcall_tuple_hints(&mut self, assign: &crate::Assign, call: &Call, left_start: usize) {
        let first_argument = match self.callable_name(&call.value).as_deref() {
            Some("pcall") => 1,
            Some("xpcall") => 2,
            _ => return,
        };
        if assign.left.len() < left_start + 2 {
            return;
        }

        if let Some(status) = assign.left[left_start].as_local() {
            self.set_hint_str(status, "success", 85);
        }

        let result_hint = call
            .arguments
            .first()
            .and_then(|callable| {
                if global_name(callable) == Some("require") {
                    call.arguments.get(first_argument).and_then(base_name_of)
                } else {
                    protected_call_result_hint(callable)
                }
            })
            .unwrap_or_else(|| "result".to_string());

        if let Some(result) = assign.left[left_start + 1].as_local() {
            self.set_hint(result, result_hint, 80);
        }
    }

    fn apply_use_state_tuple_hints(
        &mut self,
        assign: &crate::Assign,
        call: &Call,
        left_start: usize,
    ) {
        if !self.is_use_state_call(call) || assign.left.len() < left_start + 2 {
            return;
        }

        let Some(state) = assign.left[left_start].as_local() else {
            return;
        };
        let Some(setter) = assign.left[left_start + 1].as_local() else {
            return;
        };

        if let Some(setter_name) = self.local_known_name(setter)
            && let Some(state_name) = state_name_from_setter(&setter_name)
        {
            self.set_hint(state, state_name, 95);
            self.set_hint(setter, setter_name, 95);
            return;
        }

        if let Some(state_name) = self.local_known_name(state)
            && let Some(setter_name) = setter_name_for_state(&state_name)
        {
            self.set_hint(state, state_name, 95);
            self.set_hint(setter, setter_name, 95);
            return;
        }

        self.set_hint_str(state, "state", 70);
        self.set_hint_str(setter, "setState", 70);
    }

    fn collect_method_usage(&mut self, method_call: &MethodCall) {
        let RValue::Local(local) = &*method_call.value else {
            return;
        };

        match method_call.method.as_str() {
            "GetDescendants" => self.set_hint_str(local, "folder", 55),
            "IsA" => {
                if let Some(class_name) = method_call.arguments.first().and_then(string_literal) {
                    self.set_isa_hint(local, class_name);
                }
            }
            "Computed" | "ForPairs" | "ForValues" | "ForKeys" | "Observer"
            | "deriveScope" | "Hydrate" | "Spring" | "Tween" => {
                self.set_hint_str(local, "scope", 50)
            }
            "innerScope" => self.set_hint_str(local, "outerScope", 51),
            "New" if method_call.arguments.first().and_then(string_literal).is_some() => {
                self.set_hint_str(local, "scope", 50)
            }
            "RegisterType" | "RegisterCommand" | "RegisterHook" | "RegisterTypePrefix"
            | "RegisterTypeAlias" | "RegisterCommandsIn" | "RegisterTypesIn" => {
                self.set_hint_str(local, "registry", 45)
            }
            "GiveTask" => self.set_hint_str(local, "maid", 41),
            "Add" if matches!(
                method_call.arguments.first(),
                Some(RValue::Closure(_))
                    | Some(RValue::Call(_))
                    | Some(RValue::MethodCall(_))
                    | Some(RValue::Select(_))
            ) =>
            {
                self.set_hint_str(local, "maid", 41)
            }
            "ToObjectSpace" | "ToWorldSpace" | "PointToObjectSpace" | "PointToWorldSpace"
            | "VectorToObjectSpace" | "VectorToWorldSpace" | "Inverse" | "GetComponents"
            | "ToEulerAnglesXYZ" | "ToEulerAnglesYXZ" | "toEulerAnglesYXZ" | "ToAxisAngle"
            | "ToOrientation" | "Orthonormalize" => self.set_hint_str(local, "cframe", 45),
            "Dot" | "Cross" | "FuzzyEq" | "Angle" => self.set_hint_str(local, "vector", 41),
            "Disconnect" => self.set_hint_str(local, "connection", 45),
            "LoadAnimation" => self.set_hint_str(local, "animator", 42),
            _ => {}
        }
    }

    fn root_alias_spelling(&self, value: &RValue) -> Option<(String, String)> {
        let key = match value {
            RValue::Index(index) => index_key(index)
                .filter(|&key| !matches!(key, "Parent" | "Value" | "Name" | "ClassName") && self.is_handle_path(&index.left, 0))?,
            RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call))
                if matches!(call.method.as_str(), "WaitForChild" | "FindFirstChild" | "FindFirstAncestor")
                    && self.is_handle_path(&call.value, 0) =>
            {
                call.arguments.first().and_then(string_literal)?
            }
            _ => return None,
        };
        let word = key.starts_with(|c: char| c.is_ascii_uppercase())
            && key.contains(|c: char| c.is_ascii_lowercase())
            && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !word || crate::name_spelling::soft_reserved(key) {
            return None;
        }
        Some((sanitize(key)?, sanitize_preserve(key)?))
    }

    fn spelled(&self, ptr: usize, base: String) -> String {
        match self.root_spellings.get(&ptr) {
            Some((derived, spelling))
                if *derived == base
                    && !self.reserved.contains(spelling)
                    && self.module_hint.as_deref() != Some(spelling.as_str()) =>
            {
                spelling.clone()
            }
            _ => base,
        }
    }

    fn is_handle_path(&self, value: &RValue, depth: usize) -> bool {
        match value {
            RValue::Global(global) => matches!(global.0.as_slice(), b"game" | b"workspace" | b"script" | b"shared" | b"plugin" | b"_G")
                || global.0.first().is_some_and(u8::is_ascii_uppercase),
            RValue::Local(local) => {
                let ptr = local_ptr(local);
                current_name(local)
                    .or_else(|| self.hints.get(&ptr).map(|hint| self.spelled(ptr, hint.name.clone())))
                    .is_some_and(|name| name.starts_with(|c: char| c.is_ascii_uppercase()))
            }
            RValue::Index(index) if depth < 16 => {
                index_key(index).is_some_and(|key| key.starts_with(|c: char| c.is_ascii_uppercase()))
                    && self.is_handle_path(&index.left, depth + 1)
            }
            _ => false,
        }
    }

    fn guarded_lookup_qualified_hint(&self, rvalue: &RValue) -> Option<(String, u8)> {
        let RValue::Binary(binary) = rvalue else {
            return None;
        };
        let method_call = binary_lookup_method_call(binary)?;
        let child = method_call_hint(method_call)?;
        if !is_generic_lookup_child(&child) {
            return None;
        }
        let RValue::Local(receiver) = &*method_call.value else {
            return None;
        };
        let parent = self.local_known_name(receiver)?;
        if is_default_name(&parent) || name_ends_with_word(&parent, &child) {
            return None;
        }
        let qualified = sanitize(&format!("{}{}", parent, capitalize_first(&child)))?;
        Some((qualified, 63))
    }

    fn predicate_call_hint(&self, rvalue: &RValue) -> Option<String> {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = rvalue else {
            return None;
        };
        let name = self.callable_name(&call.value)?;
        sanitize(strip_predicate_prefix(crate::name_spelling::strip_private(&name))?)
    }

    fn verb_call_hint(&self, rvalue: &RValue) -> Option<String> {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = rvalue else {
            return None;
        };
        let name = self.callable_name(&call.value)?;
        sanitize(strip_verb_prefix(crate::name_spelling::strip_private(&name))?)
    }

    fn state_read_hint(&self, rvalue: &RValue) -> Option<String> {
        let value = match rvalue {
            RValue::Binary(binary) if binary.operation == BinaryOperation::Or => &*binary.left,
            value => value,
        };
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else {
            return None;
        };
        let [RValue::Index(index)] = call.arguments.as_slice() else {
            return None;
        };
        if !self.reads_state(call) {
            return None;
        }
        sanitize(index_key(index)?)
    }

    fn reads_state(&self, call: &Call) -> bool {
        self.callable_name(&call.value).is_some_and(|name| is_state_reader(&name))
    }

    fn state_value_hint(&self, rvalue: &RValue) -> Option<String> {
        let value = match rvalue {
            RValue::Binary(binary) if binary.operation == BinaryOperation::Or => &*binary.left,
            value => value,
        };
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else {
            return None;
        };
        let [RValue::Local(state)] = call.arguments.as_slice() else {
            return None;
        };
        if !self.reads_state(call) {
            return None;
        }
        state_value_name(&self.local_known_name(state)?)
    }

    fn tween_create_hint(&self, rvalue: &RValue) -> Option<String> {
        let (RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call))) =
            rvalue
        else {
            return None;
        };
        if method_call.method != "Create" {
            return None;
        }
        self.is_tween_service(&method_call.value)
            .then(|| "tween".to_string())
    }

    fn is_tween_service(&self, receiver: &RValue) -> bool {
        match receiver {
            RValue::Local(local) => self.local_known_name(local).as_deref() == Some("TweenService"),
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                method_call.method == "GetService"
                    && method_call.arguments.first().and_then(string_literal)
                        == Some("TweenService")
            }
            _ => false,
        }
    }

    fn iterates_bare_collection(&self, right: &[RValue]) -> bool {
        right.first().is_some_and(|value| match unwrap_iter_arg(value, &self.callee_aliases) {
            RValue::Local(local) => self.local_known_name(local).as_deref().is_some_and(bare_collection),
            RValue::Index(index) => index_key(index).is_some_and(bare_collection),
            _ => false,
        })
    }

    fn collection_element_name(&self, right: &[RValue]) -> Option<String> {
        for rvalue in right {
            let name = match unwrap_iter_arg(rvalue, &self.callee_aliases) {
                RValue::Local(local) => self.local_known_name(local),
                RValue::Index(index) => index_key(index).map(str::to_string),
                value => fetched_collection(value),
            };
            if let Some(name) = name
                && let Some(singular) = element_name(&name)
            {
                return Some(singular);
            }
        }
        None
    }

    fn children_or_result_hint(&mut self, local: &RcLocal) {
        let (children, result, connections) = match self.usage.get(&local_ptr(local)) {
            Some(usage) => (
                usage.create_element_fill_count >= 2 || usage.create_element_fill_in_loop,
                (usage.keyed_assign_in_loop || usage.table_insert_in_loop) && usage.returned,
                usage.connection_fills > 0 && !usage.unknown_collection_fill,
            ),
            None => (false, false, false),
        };
        if children {
            self.set_hint_str(local, "children", 48);
        } else if connections {
            self.set_hint_str(local, "connections", 52);
        } else if result {
            self.set_hint_str(local, "result", 35);
        }
    }

    fn ref_hint(&mut self, local: &RcLocal, rvalue: &RValue) {
        if is_use_ref_call(rvalue) {
            self.set_hint_str(local, "ref", 50);
        }
    }

    fn callback_hint(&mut self, local: &RcLocal) {
        let key = self.usage.get(&local_ptr(local)).and_then(|usage| {
            (!usage.callback_name_conflict)
                .then(|| usage.callback_field_name.clone())
                .flatten()
        });
        if let Some(key) = key
            && let Some(name) = sanitize_preserve(&key)
        {
            self.set_hint(local, name, 62);
        }
    }

    fn is_inlinable_temp(&self, local: &RcLocal) -> bool {
        self.counts
            .get(&local_ptr(local))
            .is_some_and(|u| u.reads == 1 && u.writes == 1 && !u.captured)
    }

    fn loaded_module_name(&self, value: &RValue) -> Option<String> {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else { return None };
        let (RValue::Local(loader), [RValue::Literal(Literal::String(_))]) = (&*call.value, call.arguments.as_slice()) else {
            return None;
        };
        let usage = self.usage.get(&local_ptr(loader))?;
        (usage.call_results == 1 && usage.assignment_sources == 1)
            .then(|| string_literal(&call.arguments[0]).and_then(pascal_name).map(str::to_string))?
    }

    fn constructed_name(&self, value: &RValue) -> Option<String> {
        let (RValue::Call(call) | RValue::Select(Select::Call(call))) = value else { return None };
        let RValue::Index(callee) = &*call.value else { return None };
        let RValue::Local(class) = &*callee.left else { return None };
        (index_key(callee) == Some("new")).then(|| self.hint_name(class).and_then(pascal_name).and_then(sanitize))?
    }

    fn import_name(&self, local: &RcLocal, value: &RValue, is_root: bool) -> Option<String> {
        if let RValue::Index(index) = value {
            if global_name(&index.left) == Some("_G") && global_name(&index.right) == Some("script") { return Some("TS".to_string()); }
            let module = module_load(&index.left).is_some()
                || matches!(&*index.left, RValue::Local(module) if self.loaded.contains(&local_ptr(module)));
            let key = index_key(index).filter(|key| is_root && module && key.starts_with(|c: char| c.is_ascii_uppercase()))?;
            return sanitize_preserve(key);
        }
        let path = module_load(value)??;
        let taken_apart = self.usage.get(&local_ptr(local)).is_some_and(|usage| usage.fields_declared != 0
            && self.counts.get(&local_ptr(local)).is_some_and(|count| count.reads == usage.fields_declared));
        if taken_apart {
            let name: String = path.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            return crate::valid_source_name(&name).then(|| format!("_{name}"));
        }
        sanitize_pascal(&path.split(|c: char| !c.is_ascii_alphanumeric()).map(capitalize_first).collect::<String>())
    }

    fn receiver_hint(&mut self, function: &crate::Function) {
        if let Some(receiver) = function.parameters.first()
            && self.usage.get(&local_ptr(receiver)).is_some_and(|usage| usage.string_fields_read.iter()
                .any(|key| key.strip_prefix('_').is_some_and(|name| name.starts_with(|c: char| c.is_ascii_lowercase()))))
        {
            self.set_hint_str(receiver, "self", 57);
        }
    }

    fn declaration_fallback_hints(&mut self, local: &RcLocal, rvalue: &RValue) {
        let inlinable_temp = self.is_inlinable_temp(local);
        if let Some(name) = self.loaded_module_name(rvalue) {
            self.set_hint(local, name, 70);
        }
        if let Some(name) = self.constructed_name(rvalue) {
            self.set_hint(local, name, 53);
        }
        match rvalue {
            RValue::Call(call) | RValue::Select(Select::Call(call))
                if global_name(&call.value) == Some("setmetatable") =>
            {
                let returned = self
                    .usage
                    .get(&local_ptr(local))
                    .is_some_and(|usage| usage.returned);
                let captured = self
                    .counts
                    .get(&local_ptr(local))
                    .is_some_and(|u| u.captured);
                let name = if returned && !captured && self.receiver_like_depth == 0 && !self.at_root
                {
                    "self"
                } else {
                    "object"
                };
                self.set_hint_str(local, name, 58);
            }
            RValue::Unary(unary) if unary.operation == UnaryOperation::Length => {
                if !inlinable_temp {
                    self.set_hint_str(local, "count", 30);
                }
            }
            RValue::Index(index) if string_literal(&index.right).is_none() => {
                let collection = match &*index.left {
                    RValue::Local(collection) => self.local_known_name(collection),
                    RValue::Index(inner) => index_key(inner).map(str::to_string),
                    RValue::Global(global) => std::str::from_utf8(&global.0).ok().map(str::to_string),
                    _ => None,
                };
                if let Some(collection) = &collection
                    && !is_default_name(collection)
                    && let Some(element) = element_name(collection)
                {
                    self.set_hint(local, element, 45);
                } else if collection.as_deref().is_some_and(bare_collection) {
                    self.set_hint_str(local, "item", 30);
                } else if let RValue::Local(collection) = &*index.left
                    && self.usage.get(&local_ptr(collection)).is_some_and(|usage| usage.typeof_conflict && usage.iterated)
                {
                    self.set_hint_str(local, "item", 39);
                }
            }
            _ => {}
        }
        let callee_noun = match rvalue {
            RValue::MethodCall(method_call) | RValue::Select(Select::MethodCall(method_call)) => {
                callee_noun_hint(&method_call.method)
            }
            RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                match static_callee(call) {
                    Some((Some("math" | "string" | "table" | "os" | "bit32" | "utf8" | "coroutine" | "task" | "debug" | "buffer" | "vector"), _))
                    | Some((None, _)) => None,
                    Some((Some(_), member)) => callee_noun_hint(member),
                    None => None,
                }
            }
            _ => None,
        };
        if let Some(name) = callee_noun {
            let member = match rvalue {
                RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => Some(call.method.as_str()),
                RValue::Call(call) | RValue::Select(Select::Call(call)) => static_callee(call).map(|(_, member)| member),
                _ => None,
            };
            let score = if member.is_some_and(|member| !CHILD_LOOKUP_METHODS.contains(&member)
                && strip_verb_prefix(&lower_first(member)).is_some()) {
                54
            } else { METHOD_NOUN_SCORE };
            let role = rvalue_name_role(rvalue, &name, 0);
            if let Some(evidence) = &mut self.evidence {
                evidence.register(local_ptr(local), local.stable_id());
            }
            self.set_hint_ptr_with_role(local_ptr(local), name, score, role);
        }
        let type_hint = local.0 .0.lock().type_hint().map(str::to_string);
        if let Some(hint) = type_hint
            && !(inlinable_temp && is_movable_single_value(rvalue))
        {
            self.set_hint(local, hint, TYPE_HINT_SCORE);
        }
    }

    fn callsite_argument_name(&self, value: &RValue) -> Option<Hint> {
        let hint = match value {
            RValue::Local(local) => match current_name(local) {
                Some(name) if !is_default_name(&name) => Some(Hint { name, score: 100, role: NameRole::Noun }),
                _ => self.hints.get(&local_ptr(local)).cloned(),
            },
            _ => rvalue_hint(value).map(|name| {
                let role = rvalue_name_role(value, &name, 0);
                let score = if is_constructor_type_name(value, &name) { TYPE_HINT_SCORE } else { 60 };
                Hint { name, score, role }
            }),
        }?;
        (!is_default_name(&hint.name) && hint.name != "_").then_some(hint)
    }

    fn interprocedural_param_hints(&mut self, block: &Block, definitions: &FunctionDefinitions) {
        if definitions.is_empty() {
            return;
        }

        let mut consensus = FxHashMap::<usize, ParamConsensus>::default();
        collect_local_function_calls(block, definitions, self, &mut consensus);
        let mut hints = Vec::new();
        for (binder, state) in consensus {
            if state.calls == 0 {
                continue;
            }
            let Some(parameters) = definitions.get(&binder) else {
                continue;
            };
            for (index, parameter) in parameters.iter().enumerate() {
                if state.valid.get(index) == Some(&true)
                    && let Some(name) = state.names.get(index).and_then(Clone::clone)
                {
                    hints.push((*parameter, name));
                }
            }
        }
        for (parameter, hint) in hints {
            self.apply_callsite_hint(parameter, hint);
        }
    }

    fn argument_hints_from_parameters(&mut self, block: &Block, definitions: &FunctionDefinitions) {
        if definitions.is_empty() {
            return;
        }
        let mut arguments = FxHashMap::<usize, Option<(u64, Hint)>>::default();
        visit_local_function_calls(block, definitions, &mut |call, _, parameters, _| {
            if call.rebuilt.is_none() {
                return;
            }
            for (argument, parameter) in call.arguments.iter().zip(parameters) {
                let RValue::Local(local) = argument else { continue };
                let ptr = local_ptr(local);
                let Some(hint) = self.hints.get(&parameter.ptr).filter(|hint| hint.score > TYPE_HINT_SCORE) else {
                    continue;
                };
                if self.hints.contains_key(&ptr)
                    || self.counts.get(&ptr).is_some_and(|usage| usage.writes > 0)
                    || current_name(local).is_some_and(|name| !is_default_name(&name))
                {
                    continue;
                }
                match arguments.entry(ptr).or_insert_with(|| Some((local.stable_id(), hint.clone()))) {
                    Some((_, agreed)) if agreed.name == hint.name && agreed.role == hint.role => {}
                    slot => *slot = None,
                }
            }
        });
        let mut arguments: Vec<_> = arguments.into_iter().filter_map(|(ptr, hint)| Some((ptr, hint?))).collect();
        arguments.sort_unstable_by_key(|&(_, (stable_id, _))| stable_id);
        for (ptr, (stable_id, hint)) in arguments {
            if let Some(evidence) = &mut self.evidence {
                evidence.register(ptr, stable_id);
            }
            self.set_hint_ptr_with_role(ptr, hint.name, ARGUMENT_HINT_SCORE.min(hint.score), hint.role);
        }
    }

    fn method_param_hints(&mut self, block: &Block, methods: Option<Methods>) {
        let mut methods = methods.unwrap_or_else(|| {
            let mut methods = Methods::default();
            crate::functions::each_ref(block, |body| {
                body.any_statement(&mut |statement| {
                    if let Statement::Assign(assign) = statement {
                        for (left, right) in assign.left.iter().zip(&assign.right) {
                            if let LValue::Index(index) = left { define_method(&mut methods, &index.right, right); }
                        }
                    }
                    crate::functions::values(statement, &mut |value| if let RValue::Table(table) = value {
                        for (key, value) in &table.0 {
                            if let Some(key) = key { define_method(&mut methods, key, value); }
                        }
                    });
                    false
                });
            });
            methods
        });
        methods.retain(|_, parameters| parameters.as_ref().is_some_and(|parameters| !parameters.is_empty()));
        if methods.is_empty() {
            return;
        }
        let mut passed = FxHashMap::<&[u8], Vec<Option<Hint>>>::default();
        let mut call = |name: &[u8], receiver: usize, arguments: &[RValue]| {
            let Some((name, Some(parameters))) = methods.get_key_value(name) else { return };
            let names = (receiver..parameters.len()).map(|index| {
                arguments.get(index - receiver).and_then(|argument| self.callsite_argument_name(argument))
            });
            let names = std::iter::repeat_n(None, receiver.min(parameters.len())).chain(names).collect::<Vec<_>>();
            match passed.entry(name) {
                std::collections::hash_map::Entry::Vacant(entry) => { entry.insert(names); }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    for (known, name) in entry.get_mut().iter_mut().zip(names) {
                        if known.as_ref().map(|hint| (&hint.name, hint.role)) != name.as_ref().map(|hint| (&hint.name, hint.role)) {
                            *known = None;
                        }
                    }
                }
            }
        };
        crate::functions::each_ref(block, |body| {
            body.any_statement(&mut |statement| {
                fn member(node: &Call) -> Option<&[u8]> {
                    let RValue::Index(callee) = &*node.value else { return None };
                    let RValue::Literal(Literal::String(name)) = &*callee.right else { return None };
                    Some(name)
                }
                match statement {
                    Statement::Call(node) => if let Some(name) = member(node) { call(name, 0, &node.arguments) },
                    Statement::MethodCall(node) => call(node.method.as_bytes(), 1, &node.arguments),
                    _ => {}
                }
                crate::functions::values(statement, &mut |value| match value {
                    RValue::Call(node) | RValue::Select(Select::Call(node)) => if let Some(name) = member(node) {
                        call(name, 0, &node.arguments)
                    },
                    RValue::MethodCall(node) | RValue::Select(Select::MethodCall(node)) => {
                        call(node.method.as_bytes(), 1, &node.arguments)
                    }
                    _ => {}
                });
                false
            });
        });
        let mut hints: Vec<_> = passed.into_iter()
            .flat_map(|(name, hints)| methods[name].as_ref().unwrap().iter().copied().zip(hints))
            .filter_map(|(parameter, hint)| Some((parameter, hint?)))
            .collect();
        hints.sort_unstable_by_key(|(parameter, _)| parameter.stable_id);
        for (parameter, hint) in hints {
            if let Some(evidence) = &mut self.evidence {
                evidence.register(parameter.ptr, parameter.stable_id);
            }
            self.set_hint_ptr_with_role(parameter.ptr, hint.name, METHOD_NOUN_SCORE.min(hint.score), hint.role);
        }
    }

    fn apply_callsite_hint(&mut self, parameter: ParameterIdentity, hint: Hint) {
        if let Some(evidence) = &mut self.evidence {
            evidence.register(parameter.ptr, parameter.stable_id);
        }
        self.set_hint_ptr_with_role(parameter.ptr, hint.name, 49.min(hint.score), hint.role);
    }

    fn props_param_qualifies(&self, param: &RcLocal) -> bool {
        match self.usage.get(&local_ptr(param)) {
            Some(usage) => {
                let distinct = usage.string_fields_read.len();
                let underscore = usage
                    .string_fields_read
                    .iter()
                    .filter(|field| field.starts_with('_'))
                    .count();
                distinct >= 3
                    && underscore * 2 <= distinct
                    && !usage.used_as_callee
                    && !usage.dynamic_indexed
                    && !usage.iterated
                    && !usage.field_written
            }
            None => false,
        }
    }

    fn usage_param_hint(&mut self, param: &RcLocal) {
        let Some(usage) = self.usage.get(&local_ptr(param)) else {
            return;
        };
        let is_player = usage.string_fields_read.contains("Character")
            || (usage.string_fields_read.contains("UserId")
                && usage.string_fields_read.contains("DisplayName"));
        let instance_shaped = usage.instance_method_seen;
        let typeof_conflict = usage.typeof_conflict;
        let typeof_type = usage.typeof_type;

        if typeof_conflict {
            self.set_hint_str(param, "value", 32);
            return;
        }
        if is_player {
            self.set_hint_str(param, "player", 44);
            return;
        }
        if instance_shaped {
            if matches!(typeof_type, Some("string") | Some("number")) {
                return;
            }
            self.set_hint_str(param, "instance", 42);
            return;
        }
        match typeof_type {
            Some("Instance") => self.set_hint_str(param, "instance", 41),
            Some("string") | Some("number") => self.set_hint_str(param, "value", 40),
            Some("function") => self.set_hint_str(param, "callback", 39),
            _ => {}
        }
    }

    fn param_dataflow_hint(&mut self, param: &RcLocal, declared: bool) {
        let Some(usage) = self.usage.get(&local_ptr(param)) else {
            return;
        };
        let instance_shaped = usage.instance_method_seen;
        let typeof_type = usage.typeof_type;
        let is_instance_typeof = typeof_type == Some("Instance");

        let field_name = if usage.field_store_conflict {
            None
        } else {
            usage
                .field_store_key
                .as_deref()
                .and_then(param_name_from_field_key)
        };
        let checked_name = usage.checked_as.name().map(str::to_string);
        let used_as_key = usage.used_as_key && !usage.used_as_callee && usage.string_fields_read.is_empty() && !usage.dynamic_indexed;
        let attr_name = if usage.attr_key_conflict {
            None
        } else {
            usage
                .attr_key
                .as_deref()
                .and_then(param_name_from_field_key)
        };
        if usage.typeof_conflict {
            let callable_role = usage.used_as_callee && !usage.typeof_non_callable && !instance_shaped;
            if callable_role { self.set_hint_str(param, "callback", 37); }
            if let Some(name) = field_name { self.set_hint(param, name, 48); }
            if let Some(name) = checked_name { self.set_hint(param, name, 49); }
            if let Some(name) = attr_name { self.set_hint(param, name, 47); }
            return;
        }
        let api_name = if usage.api_slot_conflict || instance_shaped || is_instance_typeof {
            None
        } else {
            usage.api_slot
        };
        let string_value = usage.string_method_seen && !instance_shaped && !is_instance_typeof;
        let numeric_role = !instance_shaped && !is_instance_typeof
            && !matches!(typeof_type, Some("string") | Some("function") | Some("table"));
        let repetition_count = numeric_role && usage.repetition_count && !usage.buffer_size;
        let buffer_size = numeric_role && usage.buffer_size && !usage.repetition_count;
        let or_default = if usage.or_default_conflict || instance_shaped || is_instance_typeof {
            None
        } else {
            usage.or_default_type
        };
        let callee = usage.used_as_callee
            && !instance_shaped
            && !matches!(
                typeof_type,
                Some("string") | Some("number") | Some("Instance")
            );

        let scalar_typeof = matches!(typeof_type, Some("string") | Some("number"));
        let collection_shape = !instance_shaped
            && !is_instance_typeof
            && !scalar_typeof
            && !usage.string_method_seen
            && usage.string_fields_read.is_empty()
            && usage.or_default_type != Some("number")
            && usage.or_default_type != Some("string");
        let list_name = if collection_shape && (usage.length_taken || usage.numeric_indexed) {
            Some("list")
        } else if collection_shape && usage.iterated {
            Some("items")
        } else {
            None
        };
        const STRONG_INSTANCE_KEYS: &[&str] = &[
            "ClassName", "Archivable", "AncestryChanged", "ChildAdded", "ChildRemoved",
            "DescendantAdded", "DescendantRemoving", "Destroying", "PrimaryPart",
            "AssemblyLinearVelocity", "AssemblyAngularVelocity", "Humanoid",
        ];
        const INSTANCE_PROPERTY_KEYS: &[&str] = &[
            "Name", "ClassName", "Position", "CFrame", "Size", "Anchored", "Transparency",
            "Visible", "Enabled", "Color", "Material", "CanCollide", "Text", "Adornee",
            "Parent", "Orientation", "Rotation", "Velocity", "Massless", "CanQuery", "CanTouch",
        ];
        let fields = &usage.string_fields_read;
        let property_reads = INSTANCE_PROPERTY_KEYS
            .iter()
            .filter(|key| fields.contains(**key))
            .count();
        let instance_fields = STRONG_INSTANCE_KEYS.iter().any(|key| fields.contains(*key))
            || (fields.contains("Parent") && property_reads >= 2)
            || (fields.contains("CFrame") && (fields.contains("Position") || fields.contains("Size")));
        let props_shape = usage.props_key_indexed && !instance_shaped && !is_instance_typeof;
        let instance_name = instance_fields
            && !scalar_typeof
            && !usage.string_method_seen
            && usage.or_default_type.is_none()
            && !usage.length_taken
            && !usage.numeric_indexed;
        let sequence_name = fields.contains("Keypoints") && !instance_shaped;
        let table_shape = !declared
            && !instance_shaped
            && !is_instance_typeof
            && !scalar_typeof
            && !usage.string_method_seen
            && !usage.used_as_callee
            && usage.or_default_type != Some("number")
            && usage.or_default_type != Some("string")
            && !usage.length_taken
            && !usage.numeric_indexed
            && !usage.iterated;
        let record_name = if table_shape
            && (fields.len() >= 3 || (fields.len() >= 2 && usage.field_written))
        {
            Some(if usage.field_written { "state" } else { "data" })
        } else {
            None
        };
        let object_name = table_shape && usage.custom_method_seen;

        if used_as_key {
            self.set_hint_str(param, "key", 18);
        }
        if let Some(name) = list_name {
            self.set_hint_str(param, name, 39);
        }
        if instance_name {
            self.set_hint_str(param, "instance", 40);
        }
        if props_shape {
            self.set_hint_str(param, "props", 45);
        }
        if sequence_name {
            self.set_hint_str(param, "sequence", 40);
        }
        if let Some(name) = record_name {
            self.set_hint_str(param, name, 33);
        }
        if object_name {
            self.set_hint_str(param, "object", 34);
        }
        if let Some(name) = field_name {
            self.set_hint(param, name, 48);
        }
        if let Some(name) = checked_name {
            self.set_hint(param, name, 49);
        }
        if let Some(name) = attr_name {
            self.set_hint(param, name, 47);
        }
        if let Some(slot) = api_name {
            self.set_hint_str(param, slot, 43);
        }
        if string_value {
            self.set_hint_str(param, "value", 40);
        }
        if repetition_count {
            self.set_hint_str(param, "count", 43);
        }
        if buffer_size {
            self.set_hint_str(param, "size", 43);
        }
        match or_default {
            Some("number") | Some("string") => self.set_hint_str(param, "value", 40),
            Some("table") => self.set_hint_str(param, "options", 41),
            _ => {}
        }
        if callee {
            self.set_hint_str(param, "callback", 37);
        }
    }

    fn api_slot_local_hint(&mut self, local: &RcLocal) {
        let slot = self.usage.get(&local_ptr(local)).and_then(|usage| {
            (!usage.api_slot_conflict
                && !usage.typeof_conflict
                && !usage.instance_method_seen
                && matches!(usage.typeof_type, None | Some("string")))
            .then_some(usage.api_slot)
            .flatten()
        });
        if let Some(slot) = slot {
            self.set_hint_str(local, slot, 50);
        }
    }

    fn event_callback_hint(&mut self, method_call: &MethodCall) {
        if !matches!(
            method_call.method.as_str(),
            "Connect" | "Once" | "ConnectParallel"
        ) {
            return;
        }
        let RValue::Index(index) = &*method_call.value else {
            return;
        };
        let Some(event) = index_key(index) else {
            return;
        };
        let Some(signature) = crate::naming_api::roblox_event_parameters(event) else {
            return;
        };
        let Some(RValue::Closure(closure)) = method_call.arguments.first() else {
            return;
        };
        let function = closure.function.lock();
        for (i, slot) in signature.iter().enumerate() {
            let Some(name) = *slot else {
                continue;
            };
            if let Some(param) = function.parameters.get(i) {
                self.set_hint_str(param, name, 50);
            }
        }
    }

    fn fusion_callback_hint(&mut self, method_call: &MethodCall) {
        let (position, entry): (usize, &[&'static str]) = match method_call.method.as_str() {
            "Computed" => (0, &[]),
            "ForPairs" => (1, &["key", "value"]),
            "ForKeys" => (1, &["key"]),
            "ForValues" => (1, &["value"]),
            _ => return,
        };
        let Some(RValue::Closure(closure)) = method_call.arguments.get(position) else {
            return;
        };
        let function = closure.function.lock();
        let Some(first) = function.parameters.first() else {
            return;
        };
        let called_only = self.usage.get(&local_ptr(first)).is_none_or(|usage| {
            usage.string_fields_read.is_empty() && !usage.dynamic_indexed && !usage.iterated && !usage.field_written
        });
        if !called_only {
            return;
        }
        let names = ["use", "scope"].into_iter().map(|name| (name, 46)).chain(entry.iter().map(|&name| (name, 38)));
        for (param, (name, score)) in function.parameters.iter().zip(names) {
            self.set_hint_str(param, name, score);
        }
    }

    fn comparator_hint(&mut self, call: &Call) {
        let RValue::Index(index) = &*call.value else {
            return;
        };
        if index_key(index) != Some("sort") {
            return;
        }
        let RValue::Global(global) = &*index.left else {
            return;
        };
        if global.0.as_slice() != b"table" {
            return;
        }
        let Some(RValue::Closure(closure)) = call.arguments.get(1) else {
            return;
        };
        let function = closure.function.lock();
        for (i, name) in ["a", "b"].into_iter().enumerate() {
            if let Some(param) = function.parameters.get(i) {
                self.set_hint_str(param, name, 45);
            }
        }
    }

    fn name_is_taken(&self, name: &str, policy: ReusePolicy) -> bool {
        self.reserved.contains(name)
            || (self.dont_reuse_var
                && policy == ReusePolicy::FileUnique
                && self.used_file_names.contains(name))
    }

    fn unique(&mut self, base: &str, scope: &mut Vec<String>, policy: ReusePolicy) -> String {
        let name = if !self.name_is_taken(base, policy) {
            base.to_string()
        } else if self.dont_reuse_var && policy == ReusePolicy::FileUnique {
            let mut counter = self.next_file_suffix.get(base).copied().unwrap_or(2);
            loop {
                let candidate = crate::name_spelling::suffixed(base, counter);
                counter += 1;
                if !self.name_is_taken(&candidate, policy) {
                    self.next_file_suffix.insert(base.to_string(), counter);
                    break candidate;
                }
            }
        } else {
            let mut counter = self.next_scope_suffix.get(base).copied().unwrap_or(2);
            loop {
                let candidate = crate::name_spelling::suffixed(base, counter);
                counter += 1;
                if !self.name_is_taken(&candidate, policy) {
                    self.next_scope_suffix.insert(base.to_string(), counter);
                    break candidate;
                }
            }
        };
        self.reserved.insert(name.clone());
        if self.dont_reuse_var {
            self.used_file_names.insert(name.clone());
        }
        scope.push(name.clone());
        name
    }

    fn release(&mut self, scope: Vec<String>) {
        for name in scope {
            self.reserved.remove(&name);
            rewind_scope_suffixes(&mut self.next_scope_suffix, &name);
        }
    }

    fn unused_spelling(&self, assign: &crate::Assign, local: &RcLocal, is_root: bool) -> UnusedSpelling {
        let ([_], [value]) = (assign.left.as_slice(), assign.right.as_slice()) else {
            return UnusedSpelling::Underscore;
        };
        let Some(hint) = self.hints.get(&local_ptr(local)) else {
            return UnusedSpelling::Underscore;
        };
        if hint.score < 50
            || hint.role != NameRole::Noun
            || is_generic_semantic_name(&hint.name)
            || is_constructor_type_name(value, &hint.name)
        {
            return UnusedSpelling::Underscore;
        }
        let header = match value {
            RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                global_name(&call.value) == Some("require") && call.arguments.len() == 1
            }
            RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
                matches!(call.method.as_str(), "GetService" | "WaitForChild" | "FindFirstChild" | "FindFirstAncestor")
                    && call.arguments.first().and_then(string_literal).is_some()
            }
            RValue::Index(index) => index_key(index).is_some(),
            _ => false,
        };
        if is_root && header { UnusedSpelling::SourceSpelled } else { UnusedSpelling::Hinted }
    }

    fn unused_binding_name(&self, ptr: usize, unused: UnusedSpelling) -> Option<String> {
        let hint = self.spelled(ptr, self.hints.get(&ptr)?.name.clone());
        match unused {
            UnusedSpelling::Underscore => None,
            UnusedSpelling::SourceSpelled => Some(hint),
            UnusedSpelling::Hinted => {
                let name = format!("_{}", crate::name_spelling::strip_private(&hint));
                (!matches!(name.as_str(), "_G" | "_VERSION" | "_ENV")).then_some(name)
            }
        }
    }

    fn name_one(
        &mut self,
        local: &RcLocal,
        default_prefix: &str,
        scope: &mut Vec<String>,
        policy: ReusePolicy,
        unused: UnusedSpelling,
        value: Option<&RValue>,
    ) {
        #[cfg(test)]
        preparation_tests::note_name_owner(local);
        let ptr = local_ptr(local);
        let mut lock = local.0 .0.lock();
        if !self.named.insert(ptr) {
            if let Some(name) = &lock.0
                && name != "_"
                && self.reserved.insert(name.clone())
            {
                if self.dont_reuse_var {
                    self.used_file_names.insert(name.clone());
                }
                scope.push(name.clone());
            }
            return;
        }
        if let Some(name) = lock.source_name().map(str::to_string) {
            let spelled = self.unique(&name, scope, policy);
            lock.set_counted_name(spelled, &name);
            lock.4.name_tier = crate::NameTier::Source;
            return;
        }
        if lock.0.as_deref().is_some_and(is_constant_identifier)
            && let Some(name) = lock.0.clone()
        {
            let spelled = self.unique(&name, scope, policy);
            lock.set_counted_name(spelled, &name);
            lock.4.name_tier = crate::NameTier::Evidence;
            return;
        }
        if matches!(lock.0.as_deref(), Some("controlFlowState" | "controlFlowJumped" | "controlFlowExit"))
            && let Some(name) = lock.0.clone()
        {
            let spelled = self.unique(&name, scope, policy);
            lock.set_counted_name(spelled, &name);
            return;
        }
        if !(self.rename || lock.0.is_none()) {
            return;
        }
        lock.4.name_tier = self.hints.get(&ptr)
            .map_or(crate::NameTier::Generated, |hint| crate::NameTier::from_priority(hint.score));
        if Arc::count(&local.0 .0) == 1 && !self.reserved.contains("_") {
            let base = if self.closure_locals.contains(&ptr) {
                self.hints.get(&ptr).map(|hint| hint.name.clone())
            } else {
                self.unused_binding_name(ptr, unused)
            };
            match base.map(crate::name_spelling::binding_spelling) {
                Some(base) => {
                    let spelled = self.unique(&base, scope, policy);
                    lock.set_counted_name(spelled, &base);
                }
                None => {
                    lock.0 = Some("_".to_string());
                    lock.4.name_tier = crate::NameTier::Generated;
                }
            }
            return;
        }
        let mut base = match self.hints.get(&ptr) {
            Some(hint) => self.spelled(ptr, hint.name.clone()),
            None => default_prefix.to_string(),
        };
        if !value.is_some_and(|value| matches!(value, RValue::Global(global) if global.0 == base.as_bytes())) {
            base = crate::name_spelling::binding_spelling(base);
        }
        if policy == ReusePolicy::LoopReusable
            && base == "i"
            && let Some(free) = ["i", "j", "k"].into_iter().find(|name| !self.name_is_taken(name, policy))
        {
            base = free.to_string();
        }
        let spelled = self.unique(&base, scope, policy);
        lock.set_counted_name(spelled, &base);
        lock.4.private_stem = lock.4.suffix_stem != 0 && value.is_some_and(|value| reads_private_field(value, &base));
    }

    fn collect(&mut self, block: &mut Block, is_root: bool) {
        for statement in &mut block.0 {
            self.at_root = is_root;
            let mut globals: Vec<String> = Vec::new();
            if matches!(statement, Statement::SetList(list) if list.tail.is_some()) {
                globals.push("table".to_string());
            }
            let mut functions = Vec::new();
            statement.post_traverse_values(&mut |value| -> Option<()> {
                match value {
                    Either::Right(RValue::Literal(crate::Literal::Vector(..) | crate::Literal::VectorD(..))) => {
                        globals.push(self.vector_global.to_string());
                    }
                    Either::Right(RValue::Global(global)) | Either::Left(crate::LValue::Global(global)) => {
                        match std::str::from_utf8(&global.0) {
                            Ok(name) if crate::formatter::Formatter::<std::fmt::Formatter>::is_valid_name(&global.0) => {
                                if !self.reserved.contains(name) {
                                    globals.push(name.to_string())
                                }
                            }
                            _ => globals.push("getfenv".to_string()),
                        }
                    }
                    Either::Right(RValue::Closure(closure)) => {
                        functions.push(closure.function.clone());
                    }
                    Either::Right(RValue::MethodCall(method_call))
                    | Either::Right(RValue::Select(Select::MethodCall(method_call))) => {
                        self.collect_method_usage(method_call);
                        self.event_callback_hint(method_call);
                        self.fusion_callback_hint(method_call);
                    }
                    Either::Right(RValue::Call(call))
                    | Either::Right(RValue::Select(Select::Call(call))) => {
                        self.comparator_hint(call);
                    }
                    Either::Right(RValue::Table(table)) => {
                        for (key, value) in &table.0 {
                            if let (Some(RValue::Literal(Literal::String(_))), RValue::Closure(closure)) = (key, value) {
                                self.receiver_hint(&closure.function.lock());
                            }
                        }
                    }
                    _ => {}
                }
                None
            });
            self.reserved.extend(globals);
            if let Statement::MethodCall(method_call) = &*statement {
                self.fusion_callback_hint(method_call);
            }
            for function in functions {
                let mut function = function.lock();
                let mut renders_element = None;
                for (index, param) in function.parameters.iter().enumerate() {
                    let component = index == 0 && function.name.as_deref().and_then(pascal_name).is_some()
                        && self.usage.get(&local_ptr(param)).is_some_and(|usage| !usage.string_fields_read.is_empty()
                            && !usage.used_as_callee && !usage.field_written && !usage.custom_method_seen && !usage.instance_method_seen);
                    if (component || self.props_param_qualifies(param))
                        && *renders_element.get_or_insert_with(|| {
                            uses_create_element(&function.body, &self.create_element_aliases)
                        })
                    {
                        self.set_hint_str(param, "props", 50);
                    }
                    self.callback_hint(param);
                    self.usage_param_hint(param);
                    let declared = function.parameter_name_hints.get(index).is_some_and(Option::is_some);
                    self.param_dataflow_hint(param, declared);
                }
                let receiver_like = function
                    .parameters
                    .first()
                    .and_then(|p0| self.usage.get(&local_ptr(p0)))
                    .is_some_and(|usage| {
                        !usage.string_fields_read.is_empty()
                            || usage.field_written
                            || usage.instance_method_seen
                    });
                if let Some(name) = function.name.as_deref().and_then(set_name)
                    && let [value] | [_, value] = function.parameters.as_slice()
                    && (function.parameters.len() == 1 || receiver_like)
                {
                    self.set_hint(value, name, 25);
                }
                if let Some(noun) = function.name.as_deref().and_then(helper_result_noun)
                    && let Some(returned) = only_returned_local(&function.body)
                    && !function.parameters.contains(&returned)
                {
                    self.set_hint(&returned, noun, 40);
                }
                self.receiver_like_depth += usize::from(receiver_like);
                self.collect(&mut function.body, false);
                self.receiver_like_depth -= usize::from(receiver_like);
            }

            match &*statement {
                Statement::MethodCall(method_call) => {
                    self.collect_method_usage(method_call);
                    self.event_callback_hint(method_call)
                }
                Statement::Call(call) => self.comparator_hint(call),
                Statement::Assign(assign) => {
                    for (right_index, rvalue) in assign.right.iter().enumerate() {
                        if right_index + 1 == assign.right.len()
                            && let RValue::Call(call) | RValue::Select(Select::Call(call)) = rvalue
                        {
                            self.apply_pcall_tuple_hints(assign, call, right_index);
                            self.apply_yield_tuple_hints(assign, call, right_index);
                            self.apply_use_state_tuple_hints(assign, call, right_index);
                        }
                    }

                    for (lvalue, rvalue) in assign.left.iter().zip(&assign.right) {
                        if let (LValue::Index(_), RValue::Closure(closure)) = (lvalue, rvalue) {
                            self.receiver_hint(&closure.function.lock());
                        }
                    }
                    for (index, lvalue) in assign.left.iter().enumerate() {
                        if let Some(local) = lvalue.as_local()
                            && let Some(rvalue) = assign.right.get(index)
                        {
                            let ptr = local_ptr(local);
                            let conflict = self.usage.get(&ptr).is_some_and(|u| u.incoming_parameter
                                || u.unknown_value_write || (u.assignment_sources > 1 && u.assignment_name_conflict));
                            self.children_or_result_hint(local);
                            if matches!(rvalue, RValue::Closure(_)) {
                                self.closure_locals.insert(local_ptr(local));
                                self.callback_hint(local);
                            }
                            if is_root && assign.prefix && makes_module(rvalue) {
                                self.module_table_locals.insert(local_ptr(local));
                            }
                            if let RValue::Table(table) = rvalue {
                                if !conflict && let Some(hint) = table_collection_hint(table) {
                                    self.set_hint(local, hint, 90);
                                }
                                let inlinable_temp = self
                                    .counts
                                    .get(&local_ptr(local))
                                    .is_some_and(|u| u.reads == 1 && u.writes == 1 && !u.captured);
                                if !conflict && table.0.is_empty()
                                    && !inlinable_temp
                                    && self.class_signal_locals.contains(&local_ptr(local))
                                {
                                    self.set_hint_str(local, "class", 36);
                                }
                                if !conflict && !is_root
                                    && self.usage.get(&ptr).is_some_and(|usage| usage.given_metatable && usage.returned)
                                {
                                    self.set_hint_str(local, "self", 58);
                                }
                            }
                            let collapse_candidate = self.is_collapse_candidate(local_ptr(local));
                            if !collapse_candidate {
                                if let Some(hint) = instance_constructor_hint(rvalue) {
                                    self.note_instance_assignment(local, hint);
                                } else {
                                    if !is_instance_compatible_placeholder(rvalue) {
                                        self.instance_assignment_conflicts.insert(local_ptr(local));
                                    }
                                    if let Some(hint) = assignment_hint(rvalue, &self.callee_aliases) {
                                        let role = rvalue_name_role(rvalue, &hint, 0);
                                        if let Some(evidence) = &mut self.evidence {
                                            evidence.register(ptr, local.stable_id());
                                            if conflict {
                                                evidence.record(ptr, &hint, 60, self.evidence_rule, std::panic::Location::caller());
                                                evidence.invalidate(ptr, "conflicting_assignment_names");
                                            }
                                        }
                                        if !conflict {
                                            self.set_hint_ptr_with_role(ptr, hint, 60, role);
                                        }
                                    }
                                    if !conflict && let Some(hint) = dynamic_child_lookup_rvalue_hint(rvalue) {
                                        self.set_hint(local, hint, 50);
                                    }
                                }
                                if !conflict && let RValue::Closure(closure) = rvalue
                                    && let Some(name) = closure
                                        .function
                                        .lock()
                                        .name
                                        .as_deref()
                                        .and_then(sanitize_preserve)
                                {
                                    self.set_hint(local, name, 80);
                                }
                            }
                            if assign.prefix && !collapse_candidate && !conflict {
                                if let Some(name) = self.predicate_call_hint(rvalue) {
                                    self.set_hint(local, name, 60);
                                }
                                if let Some(name) = boolean_compare_hint(rvalue) {
                                    self.set_hint(local, name, 58);
                                }
                                if let Some(name) = self.verb_call_hint(rvalue) {
                                    let score = if matches!(name.as_str(), "child" | "descendant") { 20 } else { 60 };
                                    self.set_hint(local, name, score);
                                }
                                if let Some(name) = self.tween_create_hint(rvalue) {
                                    self.set_hint(local, name, 60);
                                }
                                if let Some(name) = self.state_read_hint(rvalue) {
                                    self.set_hint(local, name, 56);
                                }
                                if let Some(name) = self.state_value_hint(rvalue) {
                                    self.set_hint(local, name, 40);
                                }
                            }
                            if assign.prefix
                                && self.is_inlinable_temp(local)
                                && is_movable_single_value(rvalue)
                            {
                                self.movable_temp_locals.insert(local_ptr(local));
                            }
                            if assign.prefix && module_load(rvalue).is_some() { self.loaded.insert(local_ptr(local)); }
                            if assign.prefix && !conflict && let Some(name) = self.import_name(local, rvalue, is_root) {
                                self.set_hint(local, name, 75);
                            }
                            let class_name = self.usage.get(&local_ptr(local)).and_then(|usage| usage.class_name.name()).map(str::to_string);
                            if let Some(name) = class_name.filter(|_| !collapse_candidate) {
                                self.set_hint(local, name, 92);
                            }
                            if assign.prefix && !collapse_candidate && !conflict {
                                self.declaration_fallback_hints(local, rvalue);
                            }
                            if !conflict { self.ref_hint(local, rvalue); }
                            if !conflict && let Some((name, score)) = self.guarded_lookup_qualified_hint(rvalue)
                            {
                                self.set_hint(local, name, score);
                            }
                            if is_root
                                && assign.prefix
                                && assign.left.len() == 1
                                && assign.right.len() == 1
                                && let Some(spelling) = self.root_alias_spelling(rvalue)
                            {
                                self.root_spellings.insert(local_ptr(local), spelling);
                            }
                        }
                    }
                }
                Statement::NumericFor(numeric_for) => {
                    self.set_hint_str(&numeric_for.counter, "i", 40);
                    if let RValue::Local(limit) = &numeric_for.limit {
                        let role = if is_number(&numeric_for.initial, 1.0) && is_number(&numeric_for.step, 1.0) {
                            "count"
                        } else {
                            "limit"
                        };
                        self.set_hint_str(limit, role, 30);
                    }
                    if let RValue::Local(step) = &numeric_for.step {
                        self.set_hint_str(step, "step", 30);
                    }
                }
                Statement::GenericFor(generic_for) => {
                    let names = iterator_names(&generic_for.right, &self.callee_aliases);
                    let element_name = self.collection_element_name(&generic_for.right).or_else(|| {
                        generic_for.right.first().and_then(|value| match unwrap_iter_arg(value, &self.callee_aliases) {
                            RValue::Local(local) if self.usage.get(&local_ptr(local)).is_some_and(|usage| usage.typeof_conflict) => Some("item".to_string()),
                            _ => None,
                        })
                    });
                    for (index, res_local) in generic_for.res_locals.iter().enumerate() {
                        self.api_slot_local_hint(res_local);
                        if index == 1
                            && let Some(element_name) = &element_name
                        {
                            self.set_hint(res_local, element_name.clone(), 47);
                            continue;
                        }
                        if index == 1 && self.iterates_bare_collection(&generic_for.right) {
                            self.set_hint_str(res_local, "item", 30);
                        }
                        let base = names
                            .as_ref()
                            .and_then(|n| n.get(index).copied())
                            .unwrap_or(if index == 0 { "k" } else { "v" });
                        match base {
                            "child" | "descendant" => {
                                self.set_context_hint_str(res_local, base, 45)
                            }
                            _ => self.set_hint_str(res_local, base, 30),
                        }
                    }
                }
                _ => {}
            }

            match &*statement {
                Statement::If(r#if) => {
                    self.collect(&mut r#if.then_block.lock(), false);
                    self.collect(&mut r#if.else_block.lock(), false);
                }
                Statement::While(r#while) => self.collect(&mut r#while.block.lock(), false),
                Statement::Repeat(repeat) => self.collect(&mut repeat.block.lock(), false),
                Statement::NumericFor(numeric_for) => {
                    self.collect(&mut numeric_for.block.lock(), false)
                }
                Statement::GenericFor(generic_for) => {
                    self.collect(&mut generic_for.block.lock(), false)
                }
                _ => {}
            }
        }

        if is_root
            && let Some(Statement::Return(ret)) = block.0.last()
            && let [RValue::Local(local)] = ret.values.as_slice()
            && self.module_table_locals.contains(&local_ptr(local))
        {
            match self.module_hint.clone() {
                Some(module_hint) => self.set_hint(local, module_hint, 100),
                None => self.set_hint_str(local, "Module", 10),
            }
        }
    }

    fn apply(&mut self, block: &mut Block, is_root: bool) {
        let mut block_scope: Vec<String> = Vec::new();
        for statement in &mut block.0 {
            if let Statement::Assign(assign) = &*statement
                && assign.prefix
            {
                let single = assign.left.len() == assign.right.len();
                for (index, lvalue) in assign.left.iter().enumerate() {
                    if let Some(local) = lvalue.as_local() {
                        let unused = if Arc::count(&local.0 .0) == 1 {
                            self.unused_spelling(assign, local, is_root)
                        } else {
                            UnusedSpelling::Underscore
                        };
                        let value = assign.right.get(index).filter(|_| single);
                        self.name_one(local, "v", &mut block_scope, ReusePolicy::FileUnique, unused, value);
                    }
                }
            }

            for function in created_functions(statement, self.creating.as_ref()) {
                let mut function = function.lock();
                let mut param_scope: Vec<String> = Vec::new();
                for (index, param) in function.parameters.iter().enumerate() {
                    if let Some(hint) = function
                        .parameter_name_hints
                        .get(index)
                        .and_then(|hint| hint.clone())
                    {
                        if let Some(evidence) = &mut self.evidence {
                            evidence.register(local_ptr(param), param.stable_id());
                            evidence.record(local_ptr(param), &hint, TYPE_HINT_SCORE,
                                "bytecode_parameter_type_fallback", std::panic::Location::caller());
                        }
                        let slot = self.hints.entry(local_ptr(param)).or_insert(Hint {
                            name: hint.clone(),
                            score: TYPE_HINT_SCORE,
                            role: NameRole::Noun,
                        });
                        if slot.score <= TYPE_HINT_SCORE {
                            *slot = Hint { name: hint, score: TYPE_HINT_SCORE, role: NameRole::Noun };
                        }
                    }
                    self.name_one(param, "p", &mut param_scope, ReusePolicy::FileUnique, UnusedSpelling::Underscore, None);
                }
                self.apply(&mut function.body, false);
                self.release(param_scope);
            }

            match &*statement {
                Statement::If(r#if) => {
                    self.apply(&mut r#if.then_block.lock(), false);
                    self.apply(&mut r#if.else_block.lock(), false);
                }
                Statement::While(r#while) => self.apply(&mut r#while.block.lock(), false),
                Statement::Repeat(repeat) => self.apply(&mut repeat.block.lock(), false),
                Statement::NumericFor(numeric_for) => {
                    let mut loop_scope: Vec<String> = Vec::new();
                    self.name_one(
                        &numeric_for.counter,
                        "v",
                        &mut loop_scope,
                        ReusePolicy::LoopReusable,
                        UnusedSpelling::Underscore,
                        None,
                    );
                    self.apply(&mut numeric_for.block.lock(), false);
                    self.release(loop_scope);
                }
                Statement::GenericFor(generic_for) => {
                    let mut loop_scope: Vec<String> = Vec::new();
                    for res_local in &generic_for.res_locals {
                        self.name_one(res_local, "v", &mut loop_scope, ReusePolicy::LoopReusable, UnusedSpelling::Underscore, None);
                    }
                    self.apply(&mut generic_for.block.lock(), false);
                    self.release(loop_scope);
                }
                _ => {}
            }
        }
        self.release(block_scope);
    }
}

fn record_local_function_call(
    call: &Call,
    ptr: usize,
    parameters: usize,
    namer: &Namer,
    consensus: &mut FxHashMap<usize, ParamConsensus>,
) {
    let state = consensus.entry(ptr).or_insert_with(|| ParamConsensus {
        calls: 0,
        names: vec![None; parameters],
        valid: vec![true; parameters],
    });
    state.calls += 1;
    for index in 0..parameters {
        let argument = call.arguments.get(index);
        if call.rebuilt.is_some() && argument.is_none_or(|argument| matches!(argument, RValue::Literal(_))) {
            continue;
        }
        let Some(name) = argument.and_then(|argument| namer.callsite_argument_name(argument)) else {
            state.valid[index] = false;
            continue;
        };
        match &mut state.names[index] {
            None => state.names[index] = Some(name),
            Some(existing) if existing.name != name.name || existing.role != name.role => state.valid[index] = false,
            Some(existing) => existing.score = existing.score.min(name.score),
        }
    }
}

fn collect_local_function_calls<P>(
    block: &Block,
    definitions: &FxHashMap<usize, Vec<P>>,
    namer: &Namer,
    consensus: &mut FxHashMap<usize, ParamConsensus>,
) {
    let mut rebuilt = FxHashMap::<usize, ParamConsensus>::default();
    let mut recursive = FxHashMap::<usize, ParamConsensus>::default();
    visit_local_function_calls(block, definitions, &mut |call, binder, parameters, own| {
        let votes = if own {
            &mut recursive
        } else if call.rebuilt.is_some() {
            &mut rebuilt
        } else {
            &mut *consensus
        };
        record_local_function_call(call, binder, parameters.len(), namer, votes);
    });
    for (binder, state) in rebuilt.into_iter().chain(recursive) {
        consensus.entry(binder).or_insert(state);
    }
}

fn visit_local_function_calls<P>(
    block: &Block,
    definitions: &FxHashMap<usize, Vec<P>>,
    visit: &mut impl FnMut(&Call, usize, &[P], bool),
) {
    visit_calls_inside(block, definitions, &mut Vec::new(), visit);
}

fn visit_calls_inside<P>(
    block: &Block,
    definitions: &FxHashMap<usize, Vec<P>>,
    inside: &mut Vec<usize>,
    visit: &mut impl FnMut(&Call, usize, &[P], bool),
) {
    for statement in &block.0 {
        if let Statement::Call(call) = statement {
            visit_local_function_call(call, definitions, inside, visit);
        }
        if let Statement::Assign(assign) = statement {
            for (index, value) in assign.right.iter().enumerate() {
                let binder = match (assign.left.get(index), value) {
                    (Some(LValue::Local(binder)), RValue::Closure(_)) if definitions.contains_key(&local_ptr(binder)) => {
                        Some(local_ptr(binder))
                    }
                    _ => None,
                };
                inside.extend(binder);
                visit_calls_in_rvalue(value, definitions, inside, visit);
                if binder.is_some() {
                    inside.pop();
                }
            }
            for left in &assign.left {
                if let LValue::Index(index) = left {
                    visit_calls_in_rvalue(&index.left, definitions, inside, visit);
                    visit_calls_in_rvalue(&index.right, definitions, inside, visit);
                }
            }
        } else {
            crate::deinline::visit_stmt_rvalues(statement, &mut |value| {
                visit_calls_in_rvalue(value, definitions, inside, visit);
                true
            });
        }
        match statement {
            Statement::If(node) => {
                visit_calls_inside(&node.then_block.lock(), definitions, inside, visit);
                visit_calls_inside(&node.else_block.lock(), definitions, inside, visit);
            }
            Statement::While(node) => visit_calls_inside(&node.block.lock(), definitions, inside, visit),
            Statement::Repeat(node) => visit_calls_inside(&node.block.lock(), definitions, inside, visit),
            Statement::NumericFor(node) => visit_calls_inside(&node.block.lock(), definitions, inside, visit),
            Statement::GenericFor(node) => visit_calls_inside(&node.block.lock(), definitions, inside, visit),
            _ => {}
        }
    }
}

fn visit_local_function_call<P>(
    call: &Call,
    definitions: &FxHashMap<usize, Vec<P>>,
    inside: &[usize],
    visit: &mut impl FnMut(&Call, usize, &[P], bool),
) {
    if let RValue::Local(binder) = &*call.value
        && let Some(parameters) = definitions.get(&local_ptr(binder))
    {
        let ptr = local_ptr(binder);
        visit(call, ptr, parameters, inside.contains(&ptr));
    }
}

fn visit_calls_in_rvalue<P>(
    value: &RValue,
    definitions: &FxHashMap<usize, Vec<P>>,
    inside: &mut Vec<usize>,
    visit: &mut impl FnMut(&Call, usize, &[P], bool),
) {
    match value {
        RValue::Call(call) | RValue::Select(Select::Call(call)) => visit_local_function_call(call, definitions, inside, visit),
        RValue::Closure(closure) => {
            visit_calls_inside(&closure.function.lock().body, definitions, inside, visit);
            return;
        }
        _ => {}
    }
    value.visit_rvalues(&mut |child| {
        visit_calls_in_rvalue(child, definitions, inside, visit);
        true
    });
}

fn created_functions(statement: &mut Statement, creating: Option<&FxHashSet<usize>>)
    -> Vec<by_address::ByAddress<Arc<parking_lot::Mutex<crate::Function>>>> {
    let mut functions = Vec::new();
    if creating.is_none_or(|creating| creating.contains(&std::ptr::from_ref(statement).addr())) {
        statement.post_traverse_values(&mut |value| -> Option<()> {
            if let Either::Right(RValue::Closure(closure)) = value {
                functions.push(closure.function.clone());
            }
            None
        });
    }
    functions
}

fn current_name(local: &RcLocal) -> Option<String> {
    local.0 .0.lock().0.clone().filter(|name| name != "_")
}

fn shadow_safe_base(name: &str) -> String {
    let base = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if base.len() == 1 {
        base.to_string()
    } else {
        name.to_string()
    }
}

fn unique_visible_name(base: &str, visible: &FxHashMap<String, usize>) -> String {
    if !visible.contains_key(base) {
        return base.to_string();
    }
    let mut counter = 2;
    loop {
        let candidate = crate::name_spelling::suffixed(base, counter);
        if !visible.contains_key(&candidate) {
            return candidate;
        }
        counter += 1;
    }
}

fn restore_visible_names(visible: &mut FxHashMap<String, usize>, undo: &mut Vec<(String, Option<usize>)>, checkpoint: usize) {
    while undo.len() > checkpoint {
        let (name, previous) = undo.pop().unwrap();
        if let Some(ptr) = previous { visible.insert(name, ptr); }
        else { visible.remove(&name); }
    }
}

fn reserve_without_shadow(local: &RcLocal, visible: &mut FxHashMap<String, usize>, undo: &mut Vec<(String, Option<usize>)>) {
    let ptr = local_ptr(local);
    let Some(mut name) = current_name(local) else {
        return;
    };

    if visible.get(&name).is_some_and(|&existing| existing != ptr) {
        let mut lock = local.0 .0.lock();
        let base = lock.namer_stem().map_or_else(|| shadow_safe_base(&name), |(stem, _)| stem.to_string());
        let mut counter = 2;
        loop {
            let candidate = crate::name_spelling::suffixed(&base, counter);
            if !visible.contains_key(&candidate) {
                lock.set_counted_name(candidate.clone(), &base);
                name = candidate;
                break;
            }
            counter += 1;
        }
    }

    let previous = visible.insert(name.clone(), ptr);
    undo.push((name, previous));
}

fn split_reused_loop_local(
    local: &mut RcLocal,
    body: &mut Block,
    visible: &FxHashMap<String, usize>,
) {
    let ptr = local_ptr(local);
    if !visible.values().any(|&existing| existing == ptr) {
        return;
    }

    let base = current_name(local)
        .map(|name| shadow_safe_base(&name))
        .unwrap_or_else(|| "v".to_string());
    let name = unique_visible_name(&base, visible);
    let mut fresh = Local::new(None);
    fresh.set_counted_name(name, &base);
    let new_local = RcLocal::new(fresh);
    let mut map = std::collections::HashMap::new();
    map.insert(local.clone(), new_local.clone());
    crate::replace_locals::replace_locals(body, &map);
    *local = new_local;
}

fn avoid_shadowing_in_function(function: &mut crate::Function, visible: &mut FxHashMap<String, usize>, undo: &mut Vec<(String, Option<usize>)>,
    creating: Option<&FxHashSet<usize>>) {
    let checkpoint = undo.len();
    for parameter in &function.parameters {
        reserve_without_shadow(parameter, visible, undo);
    }
    avoid_shadowing(&mut function.body, visible, undo, creating);
    restore_visible_names(visible, undo, checkpoint);
}

fn avoid_shadowing(block: &mut Block, visible: &mut FxHashMap<String, usize>, undo: &mut Vec<(String, Option<usize>)>,
    creating: Option<&FxHashSet<usize>>) {
    let checkpoint = undo.len();
    for statement in &mut block.0 {
        if let Statement::Assign(assign) = &*statement
            && assign.prefix
        {
            for lvalue in &assign.left {
                if let Some(local) = lvalue.as_local() {
                    reserve_without_shadow(local, visible, undo);
                }
            }
        }

        for function in created_functions(statement, creating) {
            avoid_shadowing_in_function(&mut function.lock(), visible, undo, creating);
        }

        match statement {
            Statement::If(r#if) => {
                avoid_shadowing(&mut r#if.then_block.lock(), visible, undo, creating);
                avoid_shadowing(&mut r#if.else_block.lock(), visible, undo, creating);
            }
            Statement::While(r#while) => {
                avoid_shadowing(&mut r#while.block.lock(), visible, undo, creating)
            }
            Statement::Repeat(repeat) => avoid_shadowing(&mut repeat.block.lock(), visible, undo, creating),
            Statement::NumericFor(numeric_for) => {
                let loop_checkpoint = undo.len();
                let mut body = numeric_for.block.lock();
                split_reused_loop_local(&mut numeric_for.counter, &mut body, visible);
                reserve_without_shadow(&numeric_for.counter, visible, undo);
                avoid_shadowing(&mut body, visible, undo, creating);
                restore_visible_names(visible, undo, loop_checkpoint);
            }
            Statement::GenericFor(generic_for) => {
                let loop_checkpoint = undo.len();
                let mut body = generic_for.block.lock();
                for res_local in &mut generic_for.res_locals {
                    split_reused_loop_local(res_local, &mut body, visible);
                    reserve_without_shadow(res_local, visible, undo);
                }
                avoid_shadowing(&mut body, visible, undo, creating);
                restore_visible_names(visible, undo, loop_checkpoint);
            }
            _ => {}
        }
    }
    restore_visible_names(visible, undo, checkpoint);
}

pub fn name_locals(block: &mut Block, rename: bool) {
    name_locals_with_script_name(block, rename, None);
}

pub fn name_locals_with_script_name(block: &mut Block, rename: bool, script_name: Option<&str>) {
    name_locals_with_options(block, rename, script_name, NameLocalOptions::default());
}

pub fn name_locals_with_options(
    block: &mut Block,
    rename: bool,
    script_name: Option<&str>,
    options: NameLocalOptions,
) {
    name_locals_with_evidence(block, rename, script_name, options, false);
}

/// Collect all accepted hint proposals, including losers, without retaining any
/// local ownership or changing the winner/scope/cleanup decisions.
pub fn name_locals_with_evidence(
    block: &mut Block,
    rename: bool,
    script_name: Option<&str>,
    options: NameLocalOptions,
    collect_evidence: bool,
) -> crate::naming_evidence::Report {
    name_locals_impl::<false>(block, rename, script_name, options, collect_evidence)
}

fn name_locals_impl<const REFERENCE: bool>(
    block: &mut Block, rename: bool, script_name: Option<&str>, options: NameLocalOptions,
    collect_evidence: bool,
) -> crate::naming_evidence::Report {
    let mut evidence = collect_evidence.then(crate::naming_evidence::Collector::default);
    #[cfg(test)]
    let preparation = if REFERENCE { reference::prepare(block, collect_evidence) }
        else { NamingPreparation::for_naming(block, collect_evidence) };
    #[cfg(not(test))]
    let preparation = NamingPreparation::for_naming(block, collect_evidence);
    let NamingPreparation { create_element_aliases, collapse_candidates, class_signal_locals,
        field_aliases, mut callee_aliases, counts, identities, definitions, creating, rebuilt, methods, .. } = preparation;
    callee_aliases.retain(|ptr, _| counts.get(ptr).is_some_and(|usage| usage.writes == 1));
    let mut usage = FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
    #[cfg(test)]
    if REFERENCE { reference::gather_usage(block, false, &create_element_aliases, &callee_aliases, &mut usage); }
    else { gather_usage(block, false, &create_element_aliases, &field_aliases, &callee_aliases, &mut usage); }
    #[cfg(not(test))]
    gather_usage(block, false, &create_element_aliases, &field_aliases, &callee_aliases, &mut usage);
    if let (Some(evidence), Some(identities)) = (&mut evidence, identities) {
        for (ptr, id) in identities { evidence.register(ptr, id); }
    }
    drop(field_aliases);
    for _ in 0..8 {
        let sources: Vec<_> = usage.iter().flat_map(|(ptr, fact)| {
            let stable = counts.get(ptr).is_some_and(|u| u.writes == 1);
            [
                (stable && fact.repetition_count).then_some(fact.count_role_source).flatten().map(|source| (source, false)),
                (stable && fact.buffer_size).then_some(fact.size_role_source).flatten().map(|source| (source, true)),
            ].into_iter().flatten()
        }).filter(|(source, size)| !usage.get(source).is_some_and(|fact| if *size { fact.buffer_size } else { fact.repetition_count })).collect();
        if sources.is_empty() { break; }
        for (source, size) in sources {
            let fact = usage.entry(source).or_default();
            if size { fact.buffer_size = true; } else { fact.repetition_count = true; }
        }
    }
    let mut namer = Namer {
        rename,
        dont_reuse_var: options.dont_reuse_var,
        vector_global: options.vector_spelling.global(),
        module_hint: script_name.and_then(script_module_hint),
        reserved: FxHashSet::default(),
        used_file_names: FxHashSet::default(),
        next_file_suffix: FxHashMap::default(),
        next_scope_suffix: FxHashMap::default(),
        hints: FxHashMap::default(),
        evidence,
        evidence_rule: "expression_and_usage_hint",
        context_hints: FxHashMap::default(),
        isa_families: FxHashMap::default(),
        isa_conflicts: FxHashSet::default(),
        isa_derived_hints: FxHashMap::default(),
        instance_assignment_hints: FxHashMap::default(),
        instance_assignment_conflicts: FxHashSet::default(),
        module_table_locals: FxHashSet::default(),
        loaded: FxHashSet::default(),
        named: FxHashSet::default(),
        closure_locals: FxHashSet::default(),
        usage,
        create_element_aliases,
        callee_aliases,
        counts,
        movable_temp_locals: FxHashSet::default(),
        receiver_like_depth: 0,
        at_root: false,
        collapse_candidates,
        class_signal_locals,
        root_spellings: FxHashMap::default(),
        creating,
    };
    namer.collect(block, true);
    namer.usage_based_hints();
    namer.evidence_rule = "parameter_of_argument";
    if rebuilt != Some(false) {
        namer.argument_hints_from_parameters(block, &definitions);
    }
    namer.evidence_rule = "resolved_call_consensus";
    #[cfg(test)]
    if REFERENCE { reference::interprocedural_param_hints(&mut namer, block); }
    else { namer.interprocedural_param_hints(block, &definitions); }
    #[cfg(not(test))]
    namer.interprocedural_param_hints(block, &definitions);
    namer.method_param_hints(block, methods);
    drop(definitions);
    namer.evidence_rule = "declaration_and_type_hint";
    namer.apply(block, true);
    if rename {
        avoid_shadowing(block, &mut FxHashMap::default(), &mut Vec::new(), namer.creating.as_ref());
    }
    namer.evidence.take().map(|evidence| evidence.finish(|ptr| {
        namer.hints.get(&ptr).map(|hint| (hint.name.clone(), hint.score))
    })).unwrap_or_default()
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod preparation_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn a_function_named_like_a_type_names_what_it_builds() {
        use super::type_call_name;
        assert_eq!(type_call_name("FrameClock").as_deref(), Some("frameClock"));
        assert_eq!(type_call_name("GetState").as_deref(), Some("state"));
        assert_eq!(type_call_name("PropertyOf").as_deref(), Some("property"));
        assert_eq!(type_call_name("ReplicaNew").as_deref(), Some("replica"));
        assert_eq!(type_call_name("PI"), None);
        assert_eq!(type_call_name("frameClock"), None);
    }

    #[test]
    fn a_helper_named_after_a_verb_names_what_it_returns() {
        use super::helper_result_noun;
        assert_eq!(helper_result_noun("loadTrack").as_deref(), Some("track"));
        assert_eq!(helper_result_noun("computeJaggedOffset").as_deref(), Some("jaggedOffset"));
        assert_eq!(helper_result_noun("findItemByName").as_deref(), Some("item"));
        assert_eq!(helper_result_noun("toCF").as_deref(), Some("cf"));
        assert_eq!(helper_result_noun("fade"), None);
        assert_eq!(helper_result_noun("cloneFromNode"), None);
    }

    #[test]
    fn suffix_release_restores_all_numeric_base_splits() {
        let mut cursors: rustc_hash::FxHashMap<String, usize> =
            [("v", 100), ("v2", 80), ("v22", 70), ("v02", 90), ("x", 9)]
                .into_iter().map(|(base, suffix)| (base.to_string(), suffix)).collect();
        super::rewind_scope_suffixes(&mut cursors, "v222");
        assert_eq!(cursors["v"], 100);
        assert_eq!(cursors["v2"], 22);
        assert_eq!(cursors["v22"], 2);
        super::rewind_scope_suffixes(&mut cursors, "v022");
        assert_eq!(cursors["v"], 100);
        assert_eq!(cursors["v02"], 2);
        assert_eq!(cursors["x"], 9);
    }

    use super::{
        name_locals, name_locals_with_options, name_locals_with_script_name, pluralize,
        sanitize, sanitize_preserve,
    };
    use crate::formatter::Formatter;
    use crate::{
        Assign, Binary, BinaryOperation, Block, Call, Closure, Function, GenericFor, Global, If,
        Index, LValue, Literal, MethodCall, NumericFor, RValue, RcLocal, Return, Select, Statement,
        Table, Unary, UnaryOperation, Upvalue,
    };
    use by_address::ByAddress;
    use parking_lot::Mutex;
    use std::fmt;
    use triomphe::Arc;

    fn global(name: &str) -> RValue {
        RValue::Global(Global::from(name))
    }

    fn string(value: &str) -> RValue {
        RValue::Literal(Literal::String(value.as_bytes().to_vec()))
    }

    fn number(value: f64) -> RValue {
        RValue::Literal(Literal::Number(value))
    }

    #[test]
    fn fused_preparation_matches_independent_censuses_and_retains_no_owners() {
        fn tree(seed: usize, depth: usize, class: &RcLocal) -> Block {
            let alias = RcLocal::default();
            let selected = RcLocal::default();
            let mut empty = Assign::new(vec![selected.clone().into()], vec![]);
            empty.prefix = true;
            let arm = |n| Block(vec![Assign::new(vec![selected.clone().into()], vec![number(n)]).into()]);
            let mut block = Block(vec![
                declare(&alias, Index::new(global("React"), string(if seed % 3 == 0 { "other" } else { "createElement" })).into()),
                empty.into(), If::new(global("condition"), arm(1.0), arm(2.0)).into(),
                Call::new(global("consume"), vec![selected.into()]).into(),
                Assign::new(vec![Index::new(class.clone().into(), string(if seed % 5 == 0 { "__index" } else { "field" })).into()], vec![number(0.0)]).into(),
                Call::new(global("setmetatable"), vec![number(0.0), class.clone().into()]).into(),
                MethodCall::new(class.clone().into(), "method".into(), vec![]).into(),
                Return::new(vec![Select::Call(Call::new(global("setmetatable"), vec![number(0.0), alias.clone().into()])).into(),
                    Select::MethodCall(MethodCall::new(alias.into(), "method".into(), vec![])).into()]).into(),
            ]);
            if depth > 0 {
                let child = tree(seed * 13 + 1, depth - 1, class);
                let closure = || RValue::Closure(Closure { node_origin: Default::default(),
                    function: ByAddress(Arc::new(Mutex::new(Function { body: child.clone(), ..Default::default() }))),
                    upvalues: vec![] });
                match seed % 8 {
                    0 => block.push(If::new(global("condition"), child.clone(), child).into()),
                    1 => block.push(crate::While::new(global("condition"), child).into()),
                    2 => block.push(crate::Repeat::new(global("condition"), child).into()),
                    3 => block.push(NumericFor::new(number(1.0), number(3.0), number(1.0), RcLocal::default(), child).into()),
                    4 => block.push(GenericFor::new(vec![RcLocal::default()], vec![global("items")], child).into()),
                    5 => {
                        let shared = closure();
                        block.push(Call::new(global("consume"), vec![shared.clone(), shared]).into());
                    }
                    6 => block.push(Assign::new(vec![Index::new(closure(), string("key")).into()], vec![number(0.0)]).into()),
                    _ => block.push(crate::GenericForNext::new(vec![RcLocal::default()], closure(), RcLocal::default(), RcLocal::default()).into()),
                }
            }
            block
        }
        for seed in 0..64 {
            let class = RcLocal::default();
            let mut block = tree(seed, 3, &class);
            let owners = Arc::count(&class.0.0);
            let mut aliases = Default::default();
            let mut collapses = Default::default();
            let mut classes = Default::default();
            super::collect_create_element_aliases(&mut block, &mut aliases);
            super::collect_collapse_candidates(&mut block, &mut collapses);
            super::collect_class_signals(&mut block, &mut classes);
            let actual = super::NamingPreparation::collect(&block);
            assert_eq!(actual.create_element_aliases, aliases, "aliases, seed {seed}");
            assert_eq!(actual.collapse_candidates, collapses, "collapses, seed {seed}");
            assert_eq!(actual.class_signal_locals, classes, "classes, seed {seed}");
            assert_eq!(Arc::count(&class.0.0), owners, "preparation retained a local owner");
        }
    }

    #[test]
    fn a_getter_names_the_local_it_returns() {
        let run = |name: &str, two: bool| {
            let roots = RcLocal::default();
            let other = RcLocal::default();
            let mut body = vec![
                declare(&roots, RValue::Table(Table::default())),
                Statement::Call(Call::new(global("fill"), vec![RValue::Local(roots.clone())])),
            ];
            if two {
                body.push(declare(&other, RValue::Table(Table::default())));
                body.push(If::new(global("flag"), Block(vec![ret(vec![RValue::Local(other.clone())])]), Block::default()).into());
            }
            body.push(ret(vec![RValue::Local(roots.clone())]));
            let function = Function { name: Some(name.into()), body: Block(body), ..Default::default() };
            let mut block = Block(vec![Return::new(vec![Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: vec![],
            }.into()]).into()]);
            name_locals(&mut block, true);
            name_of(&roots)
        };
        assert_eq!(run("getScanRoots", false), "scanRoots");
        assert_eq!(run("createButton", false), "button");
        assert_ne!(run("getScanRoots", true), "scanRoots");
        assert_ne!(run("update", false), "update");
    }

    #[test]
    fn evidence_preserves_unused_detection_type_fallback_and_cleanup() {
        let build = || {
            let parameter = RcLocal::default();
            let unused = RcLocal::default();
            let function = Function {
                parameters: vec![parameter.clone()],
                parameter_name_hints: vec![Some("number".into())],
                body: Block(vec![
                    declare(&unused, number(0.0)),
                    Assign::new(vec![LValue::Index(Index::new(global("record"), string("Width")))],
                        vec![parameter.clone().into()]).into(),
                ]),
                ..Default::default()
            };
            Block(vec![Return::new(vec![Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: vec![],
            }.into()]).into()])
        };
        let (mut plain, mut audited) = (build(), build());
        super::name_locals_with_evidence(&mut plain, true, None, Default::default(), false);
        let report = super::name_locals_with_evidence(&mut audited, true, None, Default::default(), true);
        assert_eq!(plain.to_string(), audited.to_string());
        assert!(audited.to_string().contains("local _ = 0"));
        let row = report.bindings.iter().find(|b| b.candidates.iter()
            .any(|c| c.rule == "bytecode_parameter_type_fallback")).unwrap();
        assert!(row.candidates.iter().any(|c| c.name == "number"));
        assert!(row.candidates.iter().any(|c| c.name == "width"));
        assert_ne!(row.selected_hint.as_ref().unwrap().0, "number");
        crate::inline_temps::inline_single_use_temps(&mut plain);
        crate::inline_temps::inline_single_use_temps(&mut audited);
        assert_eq!(plain.to_string(), audited.to_string());
    }

    #[test]
    fn identifier_hints_are_not_truncated_to_32_characters() {
        assert_eq!(
            sanitize_preserve("createAnimationFromKeyframeSequence"),
            Some("createAnimationFromKeyframeSequence".to_string())
        );
    }

    #[test]
    fn lowercase_sanitizer_preserves_constant_identifiers() {
        assert_eq!(sanitize("DEFAULT_BRUSH"), Some("DEFAULT_BRUSH".to_string()));
        assert_eq!(sanitize("RGB24"), Some("RGB24".to_string()));
        assert_eq!(sanitize("BasePart"), Some("basePart".to_string()));
    }

    #[test]
    fn constant_field_hint_preserves_its_casing() {
        let brush = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &brush,
                RValue::Index(Index::new(global("config"), string("DEFAULT_BRUSH"))),
            ),
            use_local(&brush),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&brush), "DEFAULT_BRUSH");
        assert!(
            block
                .to_string()
                .contains("local DEFAULT_BRUSH = config.DEFAULT_BRUSH")
        );
    }

    fn boolean(value: bool) -> RValue {
        RValue::Literal(Literal::Boolean(value))
    }

    fn use_local(local: &RcLocal) -> Statement {
        Statement::Call(Call::new(
            global("print"),
            vec![RValue::Local(local.clone())],
        ))
    }

    fn declare(local: &RcLocal, value: RValue) -> Statement {
        let mut assign = Assign::new(vec![LValue::Local(local.clone())], vec![value]);
        assign.prefix = true;
        assign.into()
    }

    fn name_of(local: &RcLocal) -> String {
        local.to_string()
    }

    fn named_local(name: &str) -> RcLocal {
        RcLocal::new(crate::Local::new(Some(name.to_string())))
    }

    #[test]
    fn meaningful_unique_non_shadowing_names() {
        let svc = RcLocal::default();
        let hum = RcLocal::default();
        let cfg = RcLocal::default();
        let counter = RcLocal::default();
        let callback = RcLocal::default();
        let param_a = RcLocal::default();
        let param_b = RcLocal::default();

        let svc_value = RValue::MethodCall(MethodCall::new(
            global("game"),
            "GetService".to_string(),
            vec![string("Players")],
        ));
        let hum_value = RValue::Index(Index::new(global("char"), string("Humanoid")));
        let cfg_value = global("config");

        let for_body = Block(vec![use_local(&counter)]);
        let numeric_for = NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            counter.clone(),
            for_body,
        );

        let mut function = Function::default();
        function.parameters = vec![param_a.clone(), param_b.clone()];
        function.body = Block(vec![use_local(&param_a), use_local(&param_b)]);
        let closure = Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: Vec::new(),
        };

        let mut block = Block(vec![
            declare(&svc, svc_value),
            use_local(&svc),
            declare(&hum, hum_value),
            use_local(&hum),
            declare(&cfg, cfg_value),
            use_local(&cfg),
            Statement::NumericFor(Box::new(numeric_for)),
            declare(&callback, RValue::Closure(closure)),
            use_local(&callback),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&svc), "Players");
        assert_eq!(name_of(&hum), "humanoid");
        assert_eq!(name_of(&counter), "i");
        assert_eq!(name_of(&callback), "fn");

        assert_eq!(name_of(&cfg), "config2");

        assert_eq!(name_of(&param_a), "p");
        assert_eq!(name_of(&param_b), "p2");

        let names = [
            name_of(&svc),
            name_of(&hum),
            name_of(&cfg),
            name_of(&counter),
            name_of(&callback),
            name_of(&param_a),
            name_of(&param_b),
        ];
        let used_globals = ["game", "char", "config", "print"];
        for name in &names {
            assert!(
                Formatter::<fmt::Formatter>::is_valid_name(name.as_bytes()),
                "{name} is not a valid identifier"
            );
            assert!(
                !used_globals.contains(&name.as_str()),
                "{name} shadows a referenced global"
            );
        }
        let unique: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "names are not unique: {names:?}");

        let output = block.to_string();
        assert!(
            output.contains("\n\n"),
            "expected blank lines around block statements:\n{output}"
        );
    }

    #[test]
    fn upvalues_and_generic_for() {
        let upvalue = RcLocal::default();
        let callback = RcLocal::default();
        let tbl = RcLocal::default();
        let key = RcLocal::default();
        let value = RcLocal::default();

        let upvalue_decl = declare(
            &upvalue,
            RValue::Index(Index::new(global("state"), string("Value"))),
        );

        let mut function = Function::default();
        function.body = Block(vec![use_local(&upvalue)]);
        let closure = Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: vec![Upvalue::Ref(upvalue.clone())],
        };
        let callback_decl = declare(&callback, RValue::Closure(closure));

        let tbl_decl = declare(
            &tbl,
            RValue::Index(Index::new(global("data"), string("Items"))),
        );

        let for_body = Block(vec![use_local(&key), use_local(&value)]);
        let generic_for = GenericFor::new(
            vec![key.clone(), value.clone()],
            vec![RValue::Call(Call::new(
                global("pairs"),
                vec![RValue::Local(tbl.clone())],
            ))],
            for_body,
        );

        let mut block = Block(vec![
            upvalue_decl,
            callback_decl,
            use_local(&callback),
            tbl_decl,
            Statement::GenericFor(generic_for),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&upvalue), "value");
        assert_eq!(name_of(&key), "k");
        assert_eq!(name_of(&value), "item");
        assert_eq!(name_of(&tbl), "items");

        let output = block.to_string();
        assert!(
            output.contains("print(value)"),
            "closure should reference the captured local consistently:\n{output}"
        );
    }

    #[test]
    fn getter_method_hint() {
        let kids = RcLocal::default();
        let mouse = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &kids,
                RValue::MethodCall(MethodCall::new(
                    global("workspace"),
                    "GetChildren".to_string(),
                    vec![],
                )),
            ),
            use_local(&kids),
            declare(
                &mouse,
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(kids.clone()),
                    "GetMouse".to_string(),
                    vec![],
                )),
            ),
            use_local(&mouse),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&kids), "children");
        assert_eq!(name_of(&mouse), "mouse");
    }

    #[test]
    fn ipairs_child_names_flow_through_dynamic_lookup() {
        let index = RcLocal::default();
        let child_name = RcLocal::default();
        let child = RcLocal::default();

        let child_decl = declare(
            &child,
            RValue::MethodCall(MethodCall::new(
                global("workspace"),
                "FindFirstChild".to_string(),
                vec![RValue::Local(child_name.clone())],
            )),
        );
        let loop_body = Block(vec![child_decl, use_local(&child)]);
        let generic_for = GenericFor::new(
            vec![index.clone(), child_name.clone()],
            vec![RValue::Call(Call::new(
                global("ipairs"),
                vec![RValue::Table(Table::new(vec![
                    (None, string("RevealRigs")),
                    (None, string("DoubleRigs")),
                ]))],
            ))],
            loop_body,
        );
        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&index), "i");
        assert_eq!(name_of(&child_name), "childName");
        assert_eq!(name_of(&child), "child");
        let output = block.to_string();
        assert!(
            output.contains("for i, childName in ipairs"),
            "unexpected loop binder naming:\n{output}"
        );
        assert!(
            output.contains("local child = workspace:FindFirstChild(childName)"),
            "dynamic lookup result should be named child:\n{output}"
        );
    }

    #[test]
    fn dynamic_lookup_hypernym_does_not_leak_through_require() {
        let module_name = named_local("moduleName");
        let module = RcLocal::default();
        let lookup = RValue::MethodCall(MethodCall::new(
            global("script"),
            "FindFirstChild".to_string(),
            vec![RValue::Local(module_name)],
        ));
        let mut block = Block(vec![
            declare(
                &module,
                RValue::Call(Call::new(global("require"), vec![lookup])),
            ),
            use_local(&module),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&module), "module");
    }

    #[test]
    fn concrete_isa_evidence_beats_dynamic_child_hypernym() {
        let child_name = named_local("childName");
        let child = RcLocal::default();
        let lookup = RValue::MethodCall(MethodCall::new(
            global("workspace"),
            "FindFirstChild".to_string(),
            vec![RValue::Local(child_name)],
        ));
        let isa = RValue::MethodCall(MethodCall::new(
            RValue::Local(child.clone()),
            "IsA".to_string(),
            vec![string("BasePart")],
        ));
        let mut block = Block(vec![
            declare(&child, lookup),
            If::new(isa, Block(vec![use_local(&child)]), Block::default()).into(),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&child), "part");
    }

    #[test]
    fn loop_api_slot_refuses_conflicting_or_non_string_type_facts() {
        fn typeof_guard(local: &RcLocal, ty: &str) -> RValue {
            RValue::Binary(Binary::new(
                RValue::Call(Call::new(
                    global("typeof"),
                    vec![RValue::Local(local.clone())],
                )),
                string(ty),
                BinaryOperation::Equal,
            ))
        }
        fn loop_with_guards(value: &RcLocal, guards: &[&str]) -> Statement {
            let mut body = guards
                .iter()
                .map(|ty| {
                    If::new(
                        typeof_guard(value, ty),
                        Block(vec![use_local(value)]),
                        Block::default(),
                    )
                    .into()
                })
                .collect::<Vec<Statement>>();
            body.push(method_stmt(
                global("workspace"),
                "FindFirstChild",
                vec![RValue::Local(value.clone())],
            ));
            Statement::GenericFor(GenericFor::new(
                vec![RcLocal::default(), value.clone()],
                vec![RValue::Call(Call::new(
                    global("ipairs"),
                    vec![global("values")],
                ))],
                Block(body),
            ))
        }

        let number_value = RcLocal::default();
        let conflicting_value = RcLocal::default();
        let mut block = Block(vec![
            loop_with_guards(&number_value, &["number"]),
            loop_with_guards(&conflicting_value, &["string", "Instance"]),
        ]);

        name_locals(&mut block, true);

        assert_ne!(name_of(&number_value), "childName");
        assert_ne!(name_of(&conflicting_value), "childName");
    }

    #[test]
    fn conflicting_loop_api_slots_do_not_guess_a_name() {
        let index = RcLocal::default();
        let value = RcLocal::default();
        let loop_body = Block(vec![
            method_stmt(
                global("workspace"),
                "FindFirstChild",
                vec![RValue::Local(value.clone())],
            ),
            method_stmt(
                global("instance"),
                "GetAttribute",
                vec![RValue::Local(value.clone())],
            ),
        ]);
        let generic_for = GenericFor::new(
            vec![index, value.clone()],
            vec![RValue::Call(Call::new(
                global("ipairs"),
                vec![global("values")],
            ))],
            loop_body,
        );
        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&value), "v");
    }

    #[test]
    fn usage_context_names_module_target_folders_and_descendants() {
        let workspace = RcLocal::default();
        let module = RcLocal::default();
        let folders = RcLocal::default();
        let self_param = RcLocal::default();
        let folder_param = RcLocal::default();
        let index = RcLocal::default();
        let descendant = RcLocal::default();

        let workspace_decl = declare(
            &workspace,
            RValue::MethodCall(MethodCall::new(
                global("game"),
                "GetService".to_string(),
                vec![string("Workspace")],
            )),
        );

        let module_decl = declare(&module, RValue::Table(Table::default()));
        let folders_decl = declare(
            &folders,
            RValue::Table(Table::new(vec![
                (
                    None,
                    RValue::MethodCall(MethodCall::new(
                        RValue::Local(workspace.clone()),
                        "WaitForChild".to_string(),
                        vec![string("NPCS")],
                    )),
                ),
                (
                    None,
                    RValue::MethodCall(MethodCall::new(
                        RValue::Local(workspace.clone()),
                        "FindFirstChild".to_string(),
                        vec![string("Debris")],
                    )),
                ),
                (
                    None,
                    RValue::Index(Index::new(
                        RValue::Local(workspace.clone()),
                        string("Animals"),
                    )),
                ),
            ])),
        );

        let mut collision_assign = Assign::new(
            vec![LValue::Index(Index::new(
                RValue::Local(descendant.clone()),
                string("CollisionGroup"),
            ))],
            vec![string("Default")],
        );
        collision_assign.prefix = false;

        let loop_body = Block(vec![If::new(
            RValue::MethodCall(MethodCall::new(
                RValue::Local(descendant.clone()),
                "IsA".to_string(),
                vec![string("BasePart")],
            )),
            Block(vec![Statement::Assign(collision_assign)]),
            Block::default(),
        )
        .into()]);

        let generic_for = GenericFor::new(
            vec![index.clone(), descendant.clone()],
            vec![RValue::Call(Call::new(
                global("ipairs"),
                vec![RValue::MethodCall(MethodCall::new(
                    RValue::Local(folder_param.clone()),
                    "GetDescendants".to_string(),
                    vec![],
                ))],
            ))],
            loop_body,
        );

        let mut function = Function::default();
        function.parameters = vec![self_param.clone(), folder_param.clone()];
        function.body = Block(vec![Statement::GenericFor(generic_for)]);
        let method_assign = Statement::Assign(Assign::new(
            vec![LValue::Index(Index::new(
                RValue::Local(module.clone()),
                string("DisableCollision"),
            ))],
            vec![RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: Vec::new(),
            })],
        ));

        let mut block = Block(vec![
            workspace_decl,
            module_decl,
            folders_decl,
            method_assign,
            Statement::Return(crate::Return::new(vec![RValue::Local(module.clone())])),
        ]);

        name_locals_with_script_name(&mut block, true, Some("collision.client.luau"));

        assert_eq!(name_of(&workspace), "Workspace");
        assert_eq!(name_of(&module), "Collision");
        assert_eq!(name_of(&folders), "TargetFolders");
        assert_eq!(name_of(&folder_param), "folder");
        assert_eq!(name_of(&descendant), "part");
    }

    #[test]
    fn mixed_isa_get_descendants_uses_context_name() {
        let index = RcLocal::default();
        let descendant = RcLocal::default();

        let loop_body = Block(vec![
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(descendant.clone()),
                    "IsA".to_string(),
                    vec![string("Script")],
                )),
                Block(vec![use_local(&descendant)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(descendant.clone()),
                    "IsA".to_string(),
                    vec![string("LocalScript")],
                )),
                Block(vec![use_local(&descendant)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(descendant.clone()),
                    "IsA".to_string(),
                    vec![string("BasePart")],
                )),
                Block(vec![use_local(&descendant)]),
                Block::default(),
            )
            .into(),
        ]);

        let generic_for = GenericFor::new(
            vec![index.clone(), descendant.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                global("model"),
                "GetDescendants".to_string(),
                vec![],
            ))],
            loop_body,
        );

        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&descendant), "descendant");
    }

    #[test]
    fn mixed_isa_ipairs_get_descendants_uses_context_name() {
        let index = RcLocal::default();
        let descendant = RcLocal::default();

        let loop_body = Block(vec![
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(descendant.clone()),
                    "IsA".to_string(),
                    vec![string("Script")],
                )),
                Block(vec![use_local(&descendant)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(descendant.clone()),
                    "IsA".to_string(),
                    vec![string("BasePart")],
                )),
                Block(vec![use_local(&descendant)]),
                Block::default(),
            )
            .into(),
        ]);

        let generic_for = GenericFor::new(
            vec![index.clone(), descendant.clone()],
            vec![RValue::Call(Call::new(
                global("ipairs"),
                vec![RValue::MethodCall(MethodCall::new(
                    global("model"),
                    "GetDescendants".to_string(),
                    vec![],
                ))],
            ))],
            loop_body,
        );

        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&descendant), "descendant");
    }

    #[test]
    fn script_and_local_script_isa_stays_script() {
        let index = RcLocal::default();
        let value = RcLocal::default();

        let loop_body = Block(vec![
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("Script")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("LocalScript")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
        ]);

        let generic_for = GenericFor::new(
            vec![index.clone(), value.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                global("model"),
                "GetChildren".to_string(),
                vec![],
            ))],
            loop_body,
        );

        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&value), "Script");
    }

    #[test]
    fn module_script_mixed_with_script_stays_script() {
        let index = RcLocal::default();
        let value = RcLocal::default();

        let loop_body = Block(vec![
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("ModuleScript")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("Script")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
        ]);

        let generic_for = GenericFor::new(
            vec![index.clone(), value.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                global("model"),
                "GetChildren".to_string(),
                vec![],
            ))],
            loop_body,
        );

        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&value), "Script");
    }

    #[test]
    fn mixed_effect_isa_uses_family_name() {
        let index = RcLocal::default();
        let value = RcLocal::default();

        let loop_body = Block(vec![
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("ParticleEmitter")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
            If::new(
                RValue::MethodCall(MethodCall::new(
                    RValue::Local(value.clone()),
                    "IsA".to_string(),
                    vec![string("Beam")],
                )),
                Block(vec![use_local(&value)]),
                Block::default(),
            )
            .into(),
        ]);

        let generic_for = GenericFor::new(
            vec![index.clone(), value.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                global("model"),
                "GetChildren".to_string(),
                vec![],
            ))],
            loop_body,
        );

        let mut block = Block(vec![Statement::GenericFor(generic_for)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&value), "effect");
    }

    #[test]
    fn later_cross_family_isa_clears_prior_family_hint() {
        let index = RcLocal::default();
        let value = RcLocal::default();
        let mut checks = Vec::new();
        for class in ["ParticleEmitter", "Beam", "Part"] {
            checks.push(
                If::new(
                    RValue::MethodCall(MethodCall::new(
                        RValue::Local(value.clone()),
                        "IsA".to_string(),
                        vec![string(class)],
                    )),
                    Block(vec![use_local(&value)]),
                    Block::default(),
                )
                .into(),
            );
        }
        let mut block = Block(vec![Statement::GenericFor(GenericFor::new(
            vec![index, value.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                global("model"),
                "GetChildren".to_string(),
                vec![],
            ))],
            Block(checks),
        ))]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "child");
    }

    #[test]
    fn lookup_and_constructor_class_conflict_is_refused() {
        let model = RcLocal::default();
        let lookup = RValue::MethodCall(MethodCall::new(
            global("workspace"),
            "FindFirstChild".to_string(),
            vec![string("Folder")],
        ));
        let constructor = RValue::Call(Call::new(
            RValue::Index(Index::new(global("Instance"), string("new"))),
            vec![string("Model")],
        ));
        let mut block = Block(vec![
            declare(&model, lookup),
            Statement::Assign(Assign::new(
                vec![LValue::Local(model.clone())],
                vec![constructor],
            )),
            use_local(&model),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&model), "v");
    }

    #[test]
    fn conflicting_instance_constructor_assignments_are_refused() {
        let value = RcLocal::default();
        let constructor = |class| {
            RValue::Call(Call::new(
                RValue::Index(Index::new(global("Instance"), string("new"))),
                vec![string(class)],
            ))
        };
        let mut block = Block(vec![
            declare(&value, RValue::Literal(Literal::Nil)),
            Statement::Assign(Assign::new(
                vec![LValue::Local(value.clone())],
                vec![constructor("Model")],
            )),
            Statement::Assign(Assign::new(
                vec![LValue::Local(value.clone())],
                vec![constructor("Folder")],
            )),
            use_local(&value),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "v");
    }

    #[test]
    fn incoming_parameter_and_conflicting_getter_results_keep_neutral_names() {
        for assigned in [Index::new(global("model"), string("Head")).into(),
            Call::new(Index::new(global("Instance"), string("new")).into(), vec![string("Part")]).into()]
        {
            let value = RcLocal::default();
            let function = Function { parameters: vec![value.clone()], body: Block(vec![
                If::new(global("condition"), Block(vec![Assign::new(vec![value.clone().into()],
                    vec![assigned]).into()]), Block::default()).into(),
                use_local(&value), Return::new(vec![value.clone().into()]).into(),
            ]), ..Default::default() };
            let mut block = Block(vec![Return::new(vec![closure_of(function)]).into()]);
            name_locals(&mut block, true);
            assert_eq!(name_of(&value), "p");
        }

        let value = RcLocal::default();
        let mut block = Block(vec![declare(&value, Call::new(global("getHead"), vec![]).into()),
            Assign::new(vec![value.clone().into()], vec![Call::new(global("getTail"), vec![]).into()]).into(),
            use_local(&value)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "v");
    }

    #[test]
    fn branch_rhs_names_require_consensus_before_publication() {
        for (first, second, expected) in [
            ("Head", "Tail", "v"), ("Tail", "Head", "v"), ("Head", "Head", "head"),
        ] {
            let value = RcLocal::default();
            let write = |key| Assign::new(vec![value.clone().into()],
                vec![Index::new(global("model"), string(key)).into()]).into();
            let mut block = Block(vec![declare(&value, Literal::Nil.into()),
                If::new(global("condition"), Block(vec![write(first)]), Block(vec![write(second)])).into(),
                use_local(&value), use_local(&value)]);
            let report = super::name_locals_with_evidence(&mut block, true, None, Default::default(), true);
            assert_eq!(name_of(&value), expected);
            let row = report.bindings.iter().find(|row| row.id == value.stable_id()).unwrap();
            assert_eq!(row.invalidations.contains(&"conflicting_assignment_names"), first != second);
        }
    }

    #[test]
    fn arithmetic_updates_keep_the_noun_but_a_new_role_still_vetoes_it() {
        for operation in [None, Some(BinaryOperation::Add), Some(BinaryOperation::Sub),
            Some(BinaryOperation::Mul), Some(BinaryOperation::Div), Some(BinaryOperation::IDiv),
            Some(BinaryOperation::Mod), Some(BinaryOperation::Pow)]
        {
            for conflict in [false, true] {
                let value = RcLocal::default();
                let update = match operation {
                    None => Unary::new(value.clone().into(), UnaryOperation::Negate).into(),
                    Some(op) => Binary::new(value.clone().into(), number(2.0), op).into(),
                };
                let mut block = Block(vec![declare(&value, Index::new(global("model"), string("Weight")).into()),
                    Assign::new(vec![value.clone().into()], vec![update]).into(), use_local(&value)]);
                if conflict {
                    block.push(Assign::new(vec![value.clone().into()],
                        vec![Index::new(global("model"), string("Height")).into()]).into());
                }
                name_locals(&mut block, true);
                assert_eq!(name_of(&value), if conflict { "v" } else { "weight" });
            }
        }
        let value = RcLocal::default();
        let mut block = Block(vec![declare(&value, MethodCall::new(global("model"), "Dot".into(), vec![number(1.0)]).into()),
            Assign::new(vec![value.clone().into()], vec![Unary::new(value.clone().into(), UnaryOperation::Negate).into()]).into(),
            use_local(&value)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "dot");
    }

    #[test]
    fn unknown_rhs_and_tuple_writes_veto_narrow_names_but_keep_literal_roles() {
        for tuple in [false, true] {
            for literal_role in [false, true] {
                let value = RcLocal::default();
                let unknown = RcLocal::default();
                let first = Assign::new(vec![value.clone().into()],
                    vec![Index::new(global("model"), string("Head")).into()]).into();
                let other = if tuple {
                    Assign::new(vec![unknown.clone().into(), value.clone().into()],
                        vec![Select::Call(Call::new(global("read"), vec![])).into()]).into()
                } else { Assign::new(vec![value.clone().into()], vec![unknown.into()]).into() };
                let mut block = Block(vec![declare(&value, Literal::Nil.into()),
                    If::new(global("condition"), Block(vec![first]), Block(vec![other])).into(),
                    use_local(&value), use_local(&value)]);
                if literal_role {
                    block.push(Assign::new(vec![Index::new(value.clone().into(), string("Name")).into()],
                        vec![string("Chosen")]).into());
                }
                name_locals(&mut block, true);
                assert_eq!(name_of(&value), if literal_role { "chosen" } else { "v" });
            }
        }
    }

    #[test]
    fn literal_object_names_need_unanimous_stores_and_yield_to_source_names() {
        for kind in 0..7 {
            let object = RcLocal::default();
            let store = |key, value| Assign::new(vec![Index::new(object.clone().into(), key).into()], value).into();
            let initial = if kind == 6 { Table::new(vec![(Some(string("Name")), string("Greeting"))]) }
                else { Table::default() };
            let mut block = Block(vec![declare(&object, initial.into()),
                store(string("Name"), vec![string("Greeting")]), use_local(&object)]);
            block.push(match kind {
                0 | 5 | 6 => store(string("Name"), vec![string("Greeting")]),
                1 => store(string("Name"), vec![string("Other")]),
                2 => store(string("Name"), vec![global("unknown")]),
                3 => store(global("key"), vec![string("Other")]),
                _ => Assign::new(vec![global("ignored").as_global().unwrap().clone().into(),
                    Index::new(object.clone().into(), string("Name")).into()],
                    vec![Select::Call(Call::new(global("read"), vec![])).into()]).into(),
            });
            if kind == 5 {
                object.0.lock().add_source_binding(crate::SourceBinding {
                    name: "SourceObject".into(), origin: crate::BindingOrigin::DebugLocal {
                        prototype: 0, register: 1, start_pc: 0, end_pc: 100,
                    },
                });
            }
            name_locals(&mut block, true);
            assert_eq!(name_of(&object), match kind { 0 | 6 => "greeting", 5 => "SourceObject", _ => "v" });
        }
    }

    #[test]
    fn non_instance_write_invalidates_constructor_consensus() {
        let value = RcLocal::default();
        let constructor = RValue::Call(Call::new(
            RValue::Index(Index::new(global("Instance"), string("new"))),
            vec![string("Model")],
        ));
        let mut block = Block(vec![
            declare(&value, constructor),
            Statement::Assign(Assign::new(
                vec![LValue::Local(value.clone())],
                vec![string("done")],
            )),
            use_local(&value),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "v");
    }

    #[test]
    fn multi_result_write_invalidates_constructor_consensus() {
        let ignored = RcLocal::default();
        let value = RcLocal::default();
        let constructor = RValue::Call(Call::new(
            RValue::Index(Index::new(global("Instance"), string("new"))),
            vec![string("Model")],
        ));
        let mut block = Block(vec![
            declare(&value, constructor),
            Statement::Assign(Assign::new(
                vec![LValue::Local(ignored), LValue::Local(value.clone())],
                vec![RValue::Select(Select::Call(Call::new(
                    global("getState"),
                    vec![],
                )))],
            )),
            use_local(&value),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "v");
    }

    #[test]
    fn coroutine_yield_tuple_names_values_received_on_resume() {
        fn names(namespace: &str, member: &str, followed_by_value: bool) -> (String, String) {
            let first = RcLocal::default();
            let second = RcLocal::default();
            let mut values = vec![RValue::Call(Call::new(
                RValue::Index(Index::new(global(namespace), string(member))),
                vec![number(1.0)],
            ))];
            if followed_by_value {
                values.push(number(2.0));
            }
            let mut assignment = Assign::new(
                vec![LValue::Local(first.clone()), LValue::Local(second.clone())],
                values,
            );
            assignment.prefix = true;
            let mut block = Block(vec![
                Statement::Assign(assignment),
                use_local(&first),
                use_local(&second),
            ]);
            name_locals(&mut block, true);
            (name_of(&first), name_of(&second))
        }

        assert_eq!(
            names("coroutine", "yield", false),
            ("resumeValue".into(), "resumeValue2".into())
        );
        for (namespace, member, trailing) in [
            ("coroutine", "resume", false),
            ("scheduler", "yield", false),
            ("coroutine", "yield", true),
        ] {
            let (first, second) = names(namespace, member, trailing);
            assert!(!first.starts_with("resumeValue") && !second.starts_with("resumeValue"));
        }
    }

    #[test]
    fn pcall_tuple_gets_success_and_result_names() {
        let success = RcLocal::default();
        let result = RcLocal::default();
        let mut function = Function::default();
        function.body = Block(vec![Statement::Return(crate::Return::new(vec![number(
            1.0,
        )]))]);
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: Vec::new(),
        });

        let mut pcall_assign = Assign::new(
            vec![
                LValue::Local(success.clone()),
                LValue::Local(result.clone()),
            ],
            vec![RValue::Call(Call::new(global("pcall"), vec![closure]))],
        );
        pcall_assign.prefix = true;
        let mut block = Block(vec![
            Statement::Assign(pcall_assign),
            use_local(&success),
            use_local(&result),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&success), "success");
        assert_eq!(name_of(&result), "result");
    }

    #[test]
    fn pcall_tuple_hints_only_expand_from_last_rhs() {
        let first_success = RcLocal::default();
        let fallback = RcLocal::default();
        let prefix_value = RcLocal::default();
        let later_success = RcLocal::default();
        let later_result = RcLocal::default();
        let mut function = Function::default();
        function.body = Block(vec![Statement::Return(crate::Return::new(vec![number(
            1.0,
        )]))]);
        let closure = || {
            RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function.clone()))),
                upvalues: Vec::new(),
            })
        };

        let mut non_expanding = Assign::new(
            vec![
                LValue::Local(first_success.clone()),
                LValue::Local(fallback.clone()),
            ],
            vec![
                RValue::Call(Call::new(global("pcall"), vec![closure()])),
                boolean(false),
            ],
        );
        non_expanding.prefix = true;

        let mut expanding = Assign::new(
            vec![
                LValue::Local(prefix_value.clone()),
                LValue::Local(later_success.clone()),
                LValue::Local(later_result.clone()),
            ],
            vec![
                boolean(false),
                RValue::Call(Call::new(global("pcall"), vec![closure()])),
            ],
        );
        expanding.prefix = true;

        let mut block = Block(vec![
            Statement::Assign(non_expanding),
            use_local(&first_success),
            use_local(&fallback),
            Statement::Assign(expanding),
            use_local(&prefix_value),
            use_local(&later_success),
            use_local(&later_result),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&first_success), "v");
        assert_eq!(name_of(&fallback), "v2");
        assert_eq!(name_of(&later_success), "success");
        assert_eq!(name_of(&later_result), "result");
    }

    #[test]
    fn use_state_tuple_gets_state_and_setter_names() {
        let state = RcLocal::default();
        let setter = RcLocal::default();
        let mut use_state_assign = Assign::new(
            vec![LValue::Local(state.clone()), LValue::Local(setter.clone())],
            vec![RValue::Call(Call::new(
                RValue::Index(Index::new(global("React"), string("useState"))),
                vec![boolean(false)],
            ))],
        );
        use_state_assign.prefix = true;
        let mut block = Block(vec![
            Statement::Assign(use_state_assign),
            use_local(&state),
            Statement::Call(Call::new(
                RValue::Local(setter.clone()),
                vec![boolean(true)],
            )),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&state), "state");
        assert_eq!(name_of(&setter), "setState");
    }

    #[test]
    fn module_script_name_does_not_override_non_declaration_table_assignment() {
        let module = RcLocal::default();
        let mut module_decl = Assign::new(
            vec![LValue::Local(module.clone())],
            vec![RValue::Call(Call::new(
                global("require"),
                vec![RValue::Index(Index::new(global("script"), string("Foo")))],
            ))],
        );
        module_decl.prefix = true;

        let mut reset_assign = Assign::new(
            vec![LValue::Local(module.clone())],
            vec![RValue::Table(Table::default())],
        );
        reset_assign.prefix = false;

        let mut block = Block(vec![
            Statement::Assign(module_decl),
            Statement::Assign(reset_assign),
            Statement::Return(crate::Return::new(vec![RValue::Local(module.clone())])),
        ]);

        name_locals_with_script_name(&mut block, true, Some("Collision.luau"));

        assert_eq!(name_of(&module), "v");
    }

    #[test]
    fn a_returned_table_is_the_module_and_a_component_has_its_name() {
        for (script, value, expected) in [
            (Some("Gamepad.luau"), Call::new(global("setmetatable"), vec![crate::Table::default().into(), global("Base")]).into(), "Gamepad"),
            (Some("3.luau"), crate::Table::default().into(), "Module"),
            (None, RValue::from(crate::Table::default()), "Module"),
            (None, MethodCall::new(global("Component"), "extend".to_string(), vec![string("Tooltip")]).into(), "Tooltip"),
        ] {
            let module = RcLocal::default();
            let mut block = Block(vec![declare(&module, value), Return::new(vec![RValue::Local(module.clone())]).into()]);
            name_locals_with_script_name(&mut block, true, script);
            assert_eq!(name_of(&module), expected);
        }
    }

    #[test]
    fn module_script_name_uses_dot_path_parent_for_init_modules() {
        let module = RcLocal::default();
        let mut block = Block(vec![
            declare(&module, RValue::Table(Table::default())),
            use_local(&module),
            Statement::Return(crate::Return::new(vec![RValue::Local(module.clone())])),
        ]);

        name_locals_with_script_name(
            &mut block,
            true,
            Some("ReplicatedStorage.Client.UI.Inventory.init"),
        );

        assert_eq!(name_of(&module), "Inventory");
    }

    fn declare_part(local: &RcLocal) -> Statement {
        declare(
            local,
            RValue::Call(Call::new(
                RValue::Index(Index::new(global("Instance"), string("new"))),
                vec![string("Part")],
            )),
        )
    }

    #[test]
    fn sibling_closures_reuse_base_name() {
        let part_a = RcLocal::default();
        let part_b = RcLocal::default();

        let mut fn_a = Function::default();
        fn_a.body = Block(vec![declare_part(&part_a), use_local(&part_a)]);
        let closure_a = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(fn_a))),
            upvalues: Vec::new(),
        });

        let mut fn_b = Function::default();
        fn_b.body = Block(vec![declare_part(&part_b), use_local(&part_b)]);
        let closure_b = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(fn_b))),
            upvalues: Vec::new(),
        });

        let mut block = Block(vec![
            Statement::Call(Call::new(closure_a, vec![])),
            Statement::Call(Call::new(closure_b, vec![])),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&part_a), "part");
        assert_eq!(
            name_of(&part_b),
            "part",
            "sibling closure should reuse `part`"
        );
    }

    #[test]
    fn dont_reuse_var_suffixes_regular_sibling_closure_locals() {
        let part_a = RcLocal::default();
        let part_b = RcLocal::default();

        let mut fn_a = Function::default();
        fn_a.body = Block(vec![declare_part(&part_a), use_local(&part_a)]);
        let closure_a = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(fn_a))),
            upvalues: Vec::new(),
        });

        let mut fn_b = Function::default();
        fn_b.body = Block(vec![declare_part(&part_b), use_local(&part_b)]);
        let closure_b = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(fn_b))),
            upvalues: Vec::new(),
        });

        let mut block = Block(vec![
            Statement::Call(Call::new(closure_a, vec![])),
            Statement::Call(Call::new(closure_b, vec![])),
        ]);

        name_locals_with_options(
            &mut block,
            true,
            None,
            super::NameLocalOptions {
                dont_reuse_var: true,
                ..Default::default()
            },
        );

        assert_eq!(name_of(&part_a), "part");
        assert_eq!(name_of(&part_b), "part2");
    }

    #[test]
    fn sibling_for_loops_reuse_counter() {
        let i_a = RcLocal::default();
        let i_b = RcLocal::default();

        let for_a = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            i_a.clone(),
            Block(vec![use_local(&i_a)]),
        )));
        let for_b = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            i_b.clone(),
            Block(vec![use_local(&i_b)]),
        )));

        let mut block = Block(vec![for_a, for_b]);
        name_locals(&mut block, true);

        assert_eq!(name_of(&i_a), "i");
        assert_eq!(name_of(&i_b), "i", "sibling for loop should reuse `i`");
    }

    #[test]
    fn dont_reuse_var_keeps_sibling_loop_headers_reusable() {
        let i_a = RcLocal::default();
        let i_b = RcLocal::default();
        let k_a = RcLocal::default();
        let v_a = RcLocal::default();
        let k_b = RcLocal::default();
        let v_b = RcLocal::default();

        let for_a = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            i_a.clone(),
            Block(vec![use_local(&i_a)]),
        )));
        let for_b = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            i_b.clone(),
            Block(vec![use_local(&i_b)]),
        )));
        let generic_a = Statement::GenericFor(GenericFor::new(
            vec![k_a.clone(), v_a.clone()],
            vec![global("pairs")],
            Block(vec![use_local(&k_a), use_local(&v_a)]),
        ));
        let generic_b = Statement::GenericFor(GenericFor::new(
            vec![k_b.clone(), v_b.clone()],
            vec![global("pairs")],
            Block(vec![use_local(&k_b), use_local(&v_b)]),
        ));

        let mut block = Block(vec![for_a, for_b, generic_a, generic_b]);
        name_locals_with_options(
            &mut block,
            true,
            None,
            super::NameLocalOptions {
                dont_reuse_var: true,
                ..Default::default()
            },
        );

        assert_eq!(name_of(&i_a), "i");
        assert_eq!(name_of(&i_b), "i");
        assert_eq!(name_of(&k_a), "k");
        assert_eq!(name_of(&v_a), "v");
        assert_eq!(name_of(&k_b), "k");
        assert_eq!(name_of(&v_b), "v");
    }

    #[test]
    fn dont_reuse_var_regular_local_avoids_prior_loop_header_name() {
        let k = RcLocal::default();
        let loop_v = RcLocal::default();
        let regular_v = RcLocal::default();

        let generic = Statement::GenericFor(GenericFor::new(
            vec![k.clone(), loop_v.clone()],
            vec![global("pairs")],
            Block(vec![use_local(&loop_v)]),
        ));
        let mut block = Block(vec![
            generic,
            declare(&regular_v, number(1.0)),
            use_local(&regular_v),
        ]);

        name_locals_with_options(
            &mut block,
            true,
            None,
            super::NameLocalOptions {
                dont_reuse_var: true,
                ..Default::default()
            },
        );

        assert_eq!(name_of(&loop_v), "v");
        assert_eq!(name_of(&regular_v), "v2");
    }

    #[test]
    fn already_named_branch_local_is_reserved_for_nested_scopes() {
        let shared = RcLocal::default();
        let key = RcLocal::default();
        let value = RcLocal::default();

        let then_block = Block(vec![declare(&shared, number(1.0)), use_local(&shared)]);
        let else_block = Block(vec![
            declare(&shared, number(2.0)),
            GenericFor::new(
                vec![key.clone(), value.clone()],
                vec![global("pairs")],
                Block(vec![use_local(&value)]),
            )
            .into(),
            use_local(&shared),
        ]);
        let mut block = Block(vec![If::new(global("cond"), then_block, else_block).into()]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&shared), "v");
        assert_eq!(name_of(&key), "k");
        assert_eq!(
            name_of(&value),
            "v2",
            "loop value must not shadow the already-named branch local"
        );
    }

    #[test]
    fn rename_false_preserves_existing_shadowing_names() {
        let outer = named_local("value");
        let inner = named_local("value");

        let mut function = Function::default();
        function.body = Block(vec![declare(&inner, number(2.0)), use_local(&inner)]);
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: vec![Upvalue::Ref(outer.clone())],
        });

        let mut block = Block(vec![
            declare(&outer, number(1.0)),
            Statement::Call(Call::new(closure, vec![])),
            use_local(&outer),
        ]);

        name_locals(&mut block, false);

        assert_eq!(name_of(&outer), "value");
        assert_eq!(
            name_of(&inner),
            "value",
            "rename=false must not rewrite existing shadowing names"
        );
    }

    #[test]
    fn coexisting_locals_stay_distinct() {
        let outer = RcLocal::default();
        let inner = RcLocal::default();

        let outer_decl = declare_part(&outer);

        let mut function = Function::default();
        function.body = Block(vec![
            use_local(&outer),
            declare_part(&inner),
            use_local(&inner),
        ]);
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: vec![Upvalue::Ref(outer.clone())],
        });

        let mut block = Block(vec![
            outer_decl,
            Statement::Call(Call::new(closure, vec![])),
            use_local(&outer),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&outer), "part");
        assert_eq!(
            name_of(&inner),
            "part2",
            "inner local coexisting with a visible outer `part` must be suffixed"
        );
        assert_ne!(name_of(&outer), name_of(&inner));
    }

    #[test]
    fn demo_output() {
        let players = RcLocal::default();
        let part = RcLocal::default();
        let handler = RcLocal::default();
        let i = RcLocal::default();
        let hit = RcLocal::default();

        let s1 = declare(
            &players,
            RValue::MethodCall(MethodCall::new(
                global("game"),
                "GetService".to_string(),
                vec![string("Players")],
            )),
        );
        let s2 = declare(
            &part,
            RValue::Call(Call::new(
                RValue::Index(Index::new(global("Instance"), string("new"))),
                vec![string("Part")],
            )),
        );
        let mut name_assign = Assign::new(
            vec![LValue::Index(Index::new(
                RValue::Local(part.clone()),
                string("Name"),
            ))],
            vec![string("Greeting")],
        );
        name_assign.prefix = false;
        let s3 = Statement::Assign(name_assign);
        let s4 = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0),
            number(5.0),
            number(1.0),
            i.clone(),
            Block(vec![use_local(&i)]),
        )));
        let mut function = Function::default();
        function.parameters = vec![hit.clone()];
        function.body = Block(vec![use_local(&hit)]);
        let s5 = declare(
            &handler,
            RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: Vec::new(),
            }),
        );

        let mut block = Block(vec![
            s1,
            s2,
            s3,
            s4,
            s5,
            use_local(&handler),
            use_local(&players),
        ]);
        name_locals(&mut block, true);
        println!("\n===== DECOMPILED OUTPUT =====\n{block}\n=============================");
    }

    fn field(local: &RcLocal, key: &str) -> RValue {
        RValue::Index(Index::new(RValue::Local(local.clone()), string(key)))
    }

    fn create_element(args: Vec<RValue>) -> RValue {
        RValue::Call(Call::new(
            RValue::Index(Index::new(global("react"), string("createElement"))),
            args,
        ))
    }

    fn closure_of(function: Function) -> RValue {
        RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(function))),
            upvalues: vec![],
        })
    }

    fn ret(values: Vec<RValue>) -> Statement {
        Statement::Return(Return::new(values))
    }

    fn keyed_assign(table: &RcLocal, key: RValue, value: RValue) -> Statement {
        Assign::new(
            vec![LValue::Index(Index::new(RValue::Local(table.clone()), key))],
            vec![value],
        )
        .into()
    }

    #[test]
    fn props_param_named_from_record_fields() {
        let p = RcLocal::default();
        let (a, b, c) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "visible")),
            declare(&b, field(&p, "currentTabId")),
            declare(&c, field(&p, "onClose")),
            ret(vec![create_element(vec![
                string("Frame"),
                RValue::Table(Table::default()),
            ])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "props");
    }

    #[test]
    fn props_param_refused_with_too_few_fields() {
        let p = RcLocal::default();
        let (a, b) = (RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "x")),
            declare(&b, field(&p, "y")),
            ret(vec![create_element(vec![string("Frame")])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
    }

    #[test]
    fn props_param_refused_when_invoked() {
        let p = RcLocal::default();
        let (a, b, c) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "x")),
            declare(&b, field(&p, "y")),
            declare(&c, field(&p, "z")),
            Statement::Call(Call::new(RValue::Local(p.clone()), vec![])),
            ret(vec![create_element(vec![string("Frame")])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&p), "props");
        assert_eq!(name_of(&p), "callback");
    }

    #[test]
    fn props_param_refused_when_invoked_as_selected_call() {
        let p = RcLocal::default();
        let (a, b, c) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let out_a = RcLocal::default();
        let out_b = RcLocal::default();
        let mut selected = Assign::new(
            vec![LValue::Local(out_a), LValue::Local(out_b)],
            vec![RValue::Select(Select::Call(Call::new(
                RValue::Local(p.clone()),
                vec![],
            )))],
        );
        selected.prefix = true;
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "x")),
            declare(&b, field(&p, "y")),
            declare(&c, field(&p, "z")),
            Statement::Assign(selected),
            ret(vec![create_element(vec![string("Frame")])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "callback");
    }

    fn name_param_fn(params: Vec<RcLocal>, body: Vec<Statement>) {
        let mut function = Function::default();
        function.parameters = params;
        function.body = Block(body);
        let f = RcLocal::default();
        let mut block = Block(vec![declare(&f, closure_of(function)), use_local(&f)]);
        name_locals(&mut block, true);
    }

    fn method_stmt(receiver: RValue, method: &str, args: Vec<RValue>) -> Statement {
        Statement::MethodCall(MethodCall::new(receiver, method.to_string(), args))
    }

    #[test]
    fn field_store_names_param_from_key() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![keyed_assign(
                &this,
                string("Range"),
                RValue::Local(p.clone()),
            )],
        );
        assert_eq!(name_of(&p), "range");
    }

    #[test]
    fn field_store_strips_leading_underscore() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![keyed_assign(
                &this,
                string("_balance"),
                RValue::Local(p.clone()),
            )],
        );
        assert_eq!(name_of(&p), "balance");
    }

    #[test]
    fn field_store_generic_key_refused() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![keyed_assign(
                &this,
                string("Value"),
                RValue::Local(p.clone()),
            )],
        );
        assert_ne!(name_of(&p), "value");
        assert_eq!(name_of(&p), "p2");
    }

    #[test]
    fn field_store_conflict_refused() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![
                keyed_assign(&this, string("Range"), RValue::Local(p.clone())),
                keyed_assign(&this, string("Width"), RValue::Local(p.clone())),
            ],
        );
        assert_eq!(name_of(&p), "p2");
    }

    #[test]
    fn field_store_wrapped_rhs_skipped() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        let wrapped = RValue::Call(Call::new(
            RValue::Index(Index::new(global("Vector3"), string("new"))),
            vec![RValue::Local(p.clone())],
        ));
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![keyed_assign(&this, string("Size"), wrapped)],
        );
        assert_ne!(name_of(&p), "size");
        assert_eq!(name_of(&p), "p2");
    }

    #[test]
    fn find_first_child_arg_named_child_name() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![method_stmt(
                global("workspace"),
                "FindFirstChild",
                vec![RValue::Local(p.clone())],
            )],
        );
        assert_eq!(name_of(&p), "childName");
    }

    #[test]
    fn set_attribute_literal_key_names_value() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![method_stmt(
                global("model"),
                "SetAttribute",
                vec![string("PlantKey"), RValue::Local(p.clone())],
            )],
        );
        assert_eq!(name_of(&p), "plantKey");
    }

    #[test]
    fn child_name_refused_when_also_instance() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![
                method_stmt(
                    global("workspace"),
                    "WaitForChild",
                    vec![RValue::Local(p.clone())],
                ),
                method_stmt(RValue::Local(p.clone()), "Destroy", vec![]),
            ],
        );
        assert_ne!(name_of(&p), "childName");
        assert_eq!(name_of(&p), "instance");
    }

    #[test]
    fn string_method_receiver_named_value() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![method_stmt(
                RValue::Local(p.clone()),
                "gsub",
                vec![string("%s"), string("")],
            )],
        );
        assert_eq!(name_of(&p), "value");
    }

    #[test]
    fn or_default_empty_table_named_options() {
        let (p, x) = (RcLocal::default(), RcLocal::default());
        let or_default = RValue::Binary(Binary::new(
            RValue::Local(p.clone()),
            RValue::Table(Table::default()),
            BinaryOperation::Or,
        ));
        name_param_fn(
            vec![p.clone()],
            vec![declare(&x, or_default), use_local(&x)],
        );
        assert_eq!(name_of(&p), "options");
    }

    #[test]
    fn invoked_param_named_callback() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![Statement::Call(Call::new(RValue::Local(p.clone()), vec![]))],
        );
        assert_eq!(name_of(&p), "callback");
    }

    #[test]
    fn field_store_beats_string_method() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![
                keyed_assign(&this, string("Label"), RValue::Local(p.clone())),
                method_stmt(
                    RValue::Local(p.clone()),
                    "gsub",
                    vec![string("a"), string("b")],
                ),
            ],
        );
        assert_eq!(name_of(&p), "label");
    }

    #[test]
    fn field_store_strips_trailing_digit() {
        let (this, p) = (RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![this.clone(), p.clone()],
            vec![keyed_assign(
                &this,
                string("BackgroundColor3"),
                RValue::Local(p.clone()),
            )],
        );
        assert_eq!(name_of(&p), "backgroundColor");
    }

    #[test]
    fn get_attribute_arg_named_attribute_name() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![method_stmt(
                global("model"),
                "GetAttribute",
                vec![RValue::Local(p.clone())],
            )],
        );
        assert_eq!(name_of(&p), "attributeName");
    }

    #[test]
    fn set_attribute_strips_leading_underscore() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![method_stmt(
                global("model"),
                "SetAttribute",
                vec![string("_internalFlag"), RValue::Local(p.clone())],
            )],
        );
        assert_eq!(name_of(&p), "internalFlag");
    }

    #[test]
    fn attr_key_conflict_refused() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![
                method_stmt(
                    global("a"),
                    "SetAttribute",
                    vec![string("Foo"), RValue::Local(p.clone())],
                ),
                method_stmt(
                    global("b"),
                    "SetAttribute",
                    vec![string("Bar"), RValue::Local(p.clone())],
                ),
            ],
        );
        assert_eq!(name_of(&p), "p");
    }

    #[test]
    fn api_slot_conflict_refused() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![
                method_stmt(
                    global("a"),
                    "FindFirstChild",
                    vec![RValue::Local(p.clone())],
                ),
                method_stmt(global("b"), "GetAttribute", vec![RValue::Local(p.clone())]),
            ],
        );
        assert_eq!(name_of(&p), "p");
    }

    #[test]
    fn or_default_number_named_value() {
        let (p, x) = (RcLocal::default(), RcLocal::default());
        let or_default = RValue::Binary(Binary::new(
            RValue::Local(p.clone()),
            number(1.0),
            BinaryOperation::Or,
        ));
        name_param_fn(
            vec![p.clone()],
            vec![declare(&x, or_default), use_local(&x)],
        );
        assert_eq!(name_of(&p), "value");
    }

    #[test]
    fn callee_refused_when_typeof_string() {
        let p = RcLocal::default();
        let guard = RValue::Binary(Binary::new(
            RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
            string("string"),
            BinaryOperation::Equal,
        ));
        name_param_fn(
            vec![p.clone()],
            vec![
                Statement::Call(Call::new(RValue::Local(p.clone()), vec![])),
                declare(&RcLocal::default(), guard),
            ],
        );
        assert_ne!(name_of(&p), "callback");
        assert_eq!(name_of(&p), "value");
    }

    #[test]
    fn props_param_refused_when_numeric_indexed() {
        let p = RcLocal::default();
        let (a, b, c, d) = (
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
        );
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "x")),
            declare(&b, field(&p, "y")),
            declare(&c, field(&p, "z")),
            declare(
                &d,
                RValue::Index(Index::new(RValue::Local(p.clone()), number(1.0))),
            ),
            ret(vec![create_element(vec![string("Frame")])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
    }

    #[test]
    fn a_declared_userdata_parameter_is_not_a_record() {
        let p = RcLocal::default();
        let (r, g, b) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.parameter_name_hints = vec![Some("color".to_string())];
        function.body = Block(vec![
            declare(&r, field(&p, "R")),
            declare(&g, field(&p, "G")),
            declare(&b, field(&p, "B")),
            ret(vec![boolean(true)]),
        ]);
        let helper = RcLocal::default();
        let mut block = Block(vec![declare(&helper, closure_of(function)), use_local(&helper)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "color");
    }

    #[test]
    fn props_param_refused_for_non_component() {
        let p = RcLocal::default();
        let (a, b, c) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "x")),
            declare(&b, field(&p, "y")),
            declare(&c, field(&p, "z")),
            ret(vec![boolean(true)]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "data");
    }

    #[test]
    fn children_accumulator_named_from_create_element_fill() {
        let children = RcLocal::default();
        let (k, v, list) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let loop_body = Block(vec![keyed_assign(
            &children,
            string("Paragraph_1"),
            create_element(vec![string("TextLabel"), RValue::Table(Table::default())]),
        )]);
        let generic_for = GenericFor::new(
            vec![k.clone(), v.clone()],
            vec![RValue::Call(Call::new(
                global("pairs"),
                vec![RValue::Local(list.clone())],
            ))],
            loop_body,
        );
        let mut block = Block(vec![
            declare(&children, RValue::Table(Table::default())),
            Statement::GenericFor(generic_for),
            ret(vec![RValue::Local(children.clone())]),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&children), "children");
    }

    #[test]
    fn result_accumulator_named_when_filled_in_loop_and_returned() {
        let out = RcLocal::default();
        let counter = RcLocal::default();
        let loop_body = Block(vec![keyed_assign(
            &out,
            RValue::Local(counter.clone()),
            boolean(true),
        )]);
        let numeric_for = NumericFor::new(
            number(1.0),
            number(10.0),
            number(1.0),
            counter.clone(),
            loop_body,
        );
        let mut block = Block(vec![
            declare(&out, RValue::Table(Table::default())),
            Statement::NumericFor(Box::new(numeric_for)),
            ret(vec![RValue::Local(out.clone())]),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&out), "result");
        assert_eq!(name_of(&counter), "i");
    }

    #[test]
    fn connection_collection_named_from_table_insert() {
        let connections = RcLocal::default();
        let callback = RcLocal::default();
        let connection = RValue::MethodCall(MethodCall::new(
            global("signal"),
            "Connect".to_string(),
            vec![RValue::Local(callback)],
        ));
        let insert = Statement::Call(Call::new(
            RValue::Index(Index::new(global("table"), string("insert"))),
            vec![RValue::Local(connections.clone()), connection],
        ));
        let mut block = Block(vec![
            declare(&connections, RValue::Table(Table::default())),
            insert,
            use_local(&connections),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&connections), "connections");
    }

    #[test]
    fn mixed_collection_fill_refuses_connections_name() {
        let values = RcLocal::default();
        let callback = RcLocal::default();
        let connection = RValue::MethodCall(MethodCall::new(
            global("signal"),
            "Connect".to_string(),
            vec![RValue::Local(callback)],
        ));
        let insert = |value| {
            Statement::Call(Call::new(
                RValue::Index(Index::new(global("table"), string("insert"))),
                vec![RValue::Local(values.clone()), value],
            ))
        };
        let mut block = Block(vec![
            declare(&values, RValue::Table(Table::default())),
            insert(connection),
            insert(string("not a connection")),
            use_local(&values),
        ]);

        name_locals(&mut block, true);

        assert_ne!(name_of(&values), "connections");
    }

    #[test]
    fn ref_named_from_use_ref_call() {
        let r = RcLocal::default();
        let use_ref = RValue::Call(Call::new(
            RValue::Index(Index::new(global("react"), string("useRef"))),
            vec![number(0.0)],
        ));
        let mut block = Block(vec![declare(&r, use_ref), use_local(&r)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&r), "ref");
    }

    #[test]
    fn callback_named_from_event_field() {
        let on_close = RcLocal::default();
        let layout = RcLocal::default();
        let handlers = RcLocal::default();
        let table = Table::new(vec![
            (Some(string("onClose")), RValue::Local(on_close.clone())),
            (Some(string("layout")), RValue::Local(layout.clone())),
        ]);
        let mut block = Block(vec![
            declare(&on_close, closure_of(Function::default())),
            declare(&layout, closure_of(Function::default())),
            declare(&handlers, RValue::Table(table)),
            use_local(&handlers),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&on_close), "onClose");
        assert_eq!(name_of(&layout), "fn");
    }

    #[test]
    fn forward_declared_callback_named_from_event_use() {
        let handler = RcLocal::default();
        let declaration = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(handler.clone())],
            right: Vec::new(),
            prefix: true,
            parallel: false, compound: false,
        });
        let definition = Statement::Assign(Assign::new(
            vec![LValue::Local(handler.clone())],
            vec![closure_of(Function::default())],
        ));
        let connect = Statement::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("folder"), string("ChildAdded"))),
            "Connect".to_string(),
            vec![RValue::Local(handler.clone())],
        ));
        let mut block = Block(vec![declaration, definition, connect]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&handler), "onChildAdded");
    }

    #[test]
    fn debug_function_name_outranks_event_context() {
        let handler = RcLocal::default();
        let mut function = Function::default();
        function.name = Some("rebuildCache".to_string());
        let mut block = Block(vec![
            declare(&handler, closure_of(function)),
            Statement::MethodCall(MethodCall::new(
                RValue::Index(Index::new(global("folder"), string("ChildAdded"))),
                "Connect".to_string(),
                vec![RValue::Local(handler.clone())],
            )),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&handler), "rebuildCache");
    }

    #[test]
    fn iterator_element_singularized_from_collection() {
        let crops = RcLocal::default();
        let (index, crop) = (RcLocal::default(), RcLocal::default());
        let for_body = Block(vec![use_local(&index), use_local(&crop)]);
        let generic_for = GenericFor::new(
            vec![index.clone(), crop.clone()],
            vec![RValue::Local(crops.clone())],
            for_body,
        );
        let mut block = Block(vec![
            declare(
                &crops,
                RValue::Index(Index::new(global("data"), string("Crops"))),
            ),
            Statement::GenericFor(generic_for),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&crops), "crops");
        assert_eq!(name_of(&crop), "crop");
    }

    #[test]
    fn iterator_element_refuses_non_plural_collection() {
        let status = RcLocal::default();
        let (k, v) = (RcLocal::default(), RcLocal::default());
        let for_body = Block(vec![use_local(&k), use_local(&v)]);
        let generic_for = GenericFor::new(
            vec![k.clone(), v.clone()],
            vec![RValue::Local(status.clone())],
            for_body,
        );
        let mut block = Block(vec![
            declare(
                &status,
                RValue::Index(Index::new(global("data"), string("Status"))),
            ),
            Statement::GenericFor(generic_for),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&status), "status");
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn iterator_element_uses_irregular_plural() {
        let indices = RcLocal::default();
        let (k, v) = (RcLocal::default(), RcLocal::default());
        let for_body = Block(vec![use_local(&k), use_local(&v)]);
        let generic_for = GenericFor::new(
            vec![k.clone(), v.clone()],
            vec![RValue::Local(indices.clone())],
            for_body,
        );
        let mut block = Block(vec![
            declare(
                &indices,
                RValue::Index(Index::new(global("mesh"), string("Indices"))),
            ),
            Statement::GenericFor(generic_for),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&indices), "indices");
        assert_eq!(name_of(&v), "index");
    }

    #[test]
    fn saved_iterator_preserves_method_element_and_collection_names() {
        for iterator in ["pairs", "ipairs"] {
            for (method, element_name, collection_name) in [
                ("GetChildren", "child", "children"),
                ("GetDescendants", "descendant", "descendants"),
            ] {
                let (alias, collection, key, element) = (
                    RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
                );
                let call = Call::new(RValue::Local(alias.clone()), vec![
                    method_call(global("workspace"), method, vec![]),
                ]);
                let generator = if iterator == "pairs" {
                    RValue::Select(Select::Call(call))
                } else {
                    RValue::Call(call)
                };
                let mut block = Block(vec![
                    declare(&alias, global(iterator)),
                    declare(&collection, RValue::Table(Table::default())),
                    Statement::GenericFor(GenericFor::new(
                        vec![key.clone(), element.clone()], vec![generator],
                        Block(vec![
                            use_local(&key),
                            Statement::Call(Call::new(
                                RValue::Index(Index::new(global("table"), string("insert"))),
                                vec![RValue::Local(collection.clone()), RValue::Local(element.clone())],
                            )),
                        ]),
                    )),
                    use_local(&collection),
                ]);
                name_locals(&mut block, true);
                assert_eq!(name_of(&key), "i");
                assert_eq!(name_of(&element), element_name);
                assert_eq!(name_of(&collection), collection_name);
                let Statement::GenericFor(loop_) = &block[2] else { panic!() };
                let (RValue::Call(call) | RValue::Select(Select::Call(call))) = &loop_.right[0] else { panic!() };
                assert!(matches!(&*call.value, RValue::Local(local) if local == &alias));
            }
        }
    }

    #[test]
    fn saved_iterator_preserves_collection_element_name() {
        for (iterator, key_name) in [("pairs", "k"), ("ipairs", "i"), ("next", "k")] {
            let (alias, crops, key, crop) = (
                RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
            );
            let mut block = Block(vec![
                declare(&alias, global(iterator)),
                declare(&crops, RValue::Index(Index::new(global("data"), string("Crops")))),
                Statement::GenericFor(GenericFor::new(
                    vec![key.clone(), crop.clone()],
                    vec![RValue::Call(Call::new(RValue::Local(alias), vec![RValue::Local(crops.clone())]))],
                    Block(vec![use_local(&key), use_local(&crop)]),
                )),
            ]);
            name_locals(&mut block, true);
            assert_eq!(name_of(&key), key_name);
            assert_eq!(name_of(&crop), "crop");
        }
    }

    #[test]
    fn iterator_alias_rejects_reassignments_members_and_copies() {
        for variant in ["reassigned", "captured_write", "member", "copy"] {
            let (alias, original, key, element) = (
                RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
            );
            let mut block = Block(vec![declare(&original, global("pairs"))]);
            block.push(declare(&alias, match variant {
                "member" => RValue::Index(Index::new(global("custom"), string("pairs"))),
                "copy" => RValue::Local(original),
                _ => global("pairs"),
            }));
            let replacement = || Statement::Assign(Assign::new(
                vec![LValue::Local(alias.clone())], vec![global("replacement")],
            ));
            match variant {
                "reassigned" => block.push(replacement()),
                "captured_write" => {
                    let callback = RcLocal::default();
                    block.push(declare(&callback, RValue::Closure(Closure {
                        node_origin: Default::default(),
                        function: ByAddress(Arc::new(Mutex::new(Function {
                            body: Block(vec![replacement()]), ..Function::default()
                        }))),
                        upvalues: vec![Upvalue::Ref(alias.clone())],
                    })));
                    block.push(use_local(&callback));
                }
                _ => {}
            }
            block.push(Statement::GenericFor(GenericFor::new(
                vec![key.clone(), element.clone()],
                vec![RValue::Call(Call::new(RValue::Local(alias.clone()), vec![
                    method_call(global("workspace"), "GetChildren", vec![]),
                ]))],
                Block(vec![use_local(&key), use_local(&element)]),
            )));
            name_locals(&mut block, true);
            assert_ne!(name_of(&element), "child", "{variant}");
        }
    }

    #[test]
    fn captured_iterator_alias_keeps_nested_child_name_distinct() {
        let outer_child = RcLocal::default();
        let (alias, callback, key, child) = (
            RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
        );
        let function = Function {
            body: Block(vec![Statement::GenericFor(GenericFor::new(
                vec![key.clone(), child.clone()],
                vec![RValue::Call(Call::new(RValue::Local(alias.clone()), vec![
                    method_call(global("workspace"), "GetChildren", vec![]),
                ]))],
                Block(vec![use_local(&key), use_local(&child), use_local(&outer_child)]),
            ))]),
            ..Function::default()
        };
        let mut block = Block(vec![
            declare(&outer_child, RValue::Index(Index::new(global("state"), string("child")))),
            declare(&alias, global("pairs")),
            declare(&callback, RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: vec![Upvalue::Copy(alias), Upvalue::Ref(outer_child.clone())],
            })),
            use_local(&callback),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&outer_child), "child");
        assert_eq!(name_of(&child), "child2");
        assert!(block.to_string().contains("print(child)"));
    }

    #[test]
    fn irregular_plural_names_roundtrip_without_guessing_ambiguous_words() {
        for &(plural, singular) in super::IRREGULAR_PLURALS {
            assert_eq!(super::singularize(plural).as_deref(), Some(singular));
            assert_eq!(super::singularize(&plural.to_ascii_uppercase()).as_deref(), Some(singular));
            assert_eq!(super::pluralize(singular).as_deref(), Some(plural));
            assert_eq!(super::pluralize(plural).as_deref(), Some(plural));
        }
        for word in ["axes", "bases", "status", "species", "series", "data", "đứa trẻ"] {
            assert_eq!(super::singularize(word), None, "{word}");
        }
    }

    #[test]
    fn element_names_of_collections() {
        for (collection, element) in [("parts", "part"), ("modulesByName", "module"), ("zoneIdToZoneObj", "zoneObj"),
            ("pointList", "point"), ("partsList", "part"), ("questArray", "quest"), ("dtorMap", "dtor"), ("CHANNEL_NAMES", "channelName")]
        {
            assert_eq!(super::element_name(collection).as_deref(), Some(element), "{collection}");
        }
        for collection in ["list", "historyToKeep", "standBy", "Map", "status"] {
            assert_eq!(super::element_name(collection), None, "{collection}");
        }
        assert!(super::bare_collection("list2") && !super::bare_collection("lists"));
    }

    #[test]
    fn children_refused_for_single_inline_element() {
        let t = RcLocal::default();
        let mut block = Block(vec![
            declare(&t, RValue::Table(Table::default())),
            keyed_assign(&t, string("Padding"), number(8.0)),
            keyed_assign(
                &t,
                string("Icon"),
                create_element(vec![string("ImageLabel"), RValue::Table(Table::default())]),
            ),
            ret(vec![RValue::Local(t.clone())]),
        ]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&t), "children");
    }

    #[test]
    fn children_from_table_insert_create_element_in_loop() {
        let children = RcLocal::default();
        let (k, v, list) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let insert = Statement::Call(Call::new(
            RValue::Index(Index::new(global("table"), string("insert"))),
            vec![
                RValue::Local(children.clone()),
                create_element(vec![string("TextLabel"), RValue::Table(Table::default())]),
            ],
        ));
        let generic_for = GenericFor::new(
            vec![k.clone(), v.clone()],
            vec![RValue::Call(Call::new(
                global("pairs"),
                vec![RValue::Local(list.clone())],
            ))],
            Block(vec![insert]),
        );
        let mut block = Block(vec![
            declare(&children, RValue::Table(Table::default())),
            Statement::GenericFor(generic_for),
            ret(vec![RValue::Local(children.clone())]),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&children), "children");
    }

    #[test]
    fn callback_named_from_setter_field() {
        let setter = RcLocal::default();
        let handlers = RcLocal::default();
        let table = Table::new(vec![(
            Some(string("setVisible")),
            RValue::Local(setter.clone()),
        )]);
        let mut block = Block(vec![
            declare(&setter, closure_of(Function::default())),
            declare(&handlers, RValue::Table(table)),
            use_local(&handlers),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&setter), "setVisible");
    }

    fn guarded_find(receiver: RValue, child: &str) -> RValue {
        RValue::Binary(Binary::new(
            receiver.clone(),
            RValue::MethodCall(MethodCall::new(
                receiver,
                "FindFirstChild".to_string(),
                vec![string(child)],
            )),
            BinaryOperation::And,
        ))
    }

    fn find_first_child(receiver: RValue, child: &str) -> RValue {
        RValue::MethodCall(MethodCall::new(
            receiver,
            "FindFirstChild".to_string(),
            vec![string(child)],
        ))
    }

    #[test]
    fn or_primary_field_names_local() {
        let local_player = named_local("localPlayer");
        let character = RcLocal::default();
        let value = RValue::Binary(Binary::new(
            RValue::Index(Index::new(
                RValue::Local(local_player.clone()),
                string("Character"),
            )),
            RValue::MethodCall(MethodCall::new(
                RValue::Index(Index::new(
                    RValue::Local(local_player.clone()),
                    string("CharacterAdded"),
                )),
                "Wait".to_string(),
                vec![],
            )),
            BinaryOperation::Or,
        ));
        let mut block = Block(vec![
            declare(&character, value),
            use_local(&character),
            use_local(&local_player),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&character), "character");
    }

    #[test]
    fn and_guard_field_rhs_names_local() {
        let inst = named_local("inst");
        let parent = RcLocal::default();
        let value = RValue::Binary(Binary::new(
            RValue::Local(inst.clone()),
            RValue::Index(Index::new(RValue::Local(inst.clone()), string("Parent"))),
            BinaryOperation::And,
        ));
        let mut block = Block(vec![
            declare(&parent, value),
            use_local(&parent),
            use_local(&inst),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&parent), "parent");
    }

    #[test]
    fn and_guard_method_lookup_still_named() {
        let inst = named_local("inst");
        let humanoid = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &humanoid,
                guarded_find(RValue::Local(inst.clone()), "Humanoid"),
            ),
            use_local(&humanoid),
            use_local(&inst),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&humanoid), "humanoid");
    }

    #[test]
    fn or_left_associated_chain_names_leftmost() {
        let first = RcLocal::default();
        let inner = RValue::Binary(Binary::new(
            RValue::Index(Index::new(global("a"), string("First"))),
            global("b"),
            BinaryOperation::Or,
        ));
        let value = RValue::Binary(Binary::new(inner, global("c"), BinaryOperation::Or));
        let mut block = Block(vec![declare(&first, value), use_local(&first)]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&first), "first");
    }

    #[test]
    fn binary_with_unnameable_operands_stays_default() {
        let alpha = named_local("alpha");
        let beta = named_local("beta");
        let result = RcLocal::default();
        let value = RValue::Binary(Binary::new(
            RValue::Local(alpha.clone()),
            RValue::Local(beta.clone()),
            BinaryOperation::And,
        ));
        let mut block = Block(vec![
            declare(&result, value),
            use_local(&result),
            use_local(&alpha),
            use_local(&beta),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&result), "v");
    }

    #[test]
    fn guarded_lookup_names_and_qualifies_generic_children() {
        let world = RcLocal::default();
        let seeds = RcLocal::default();
        let pots = RcLocal::default();
        let seeds_client = RcLocal::default();
        let pots_client = RcLocal::default();

        let mut block = Block(vec![
            declare(&world, find_first_child(global("workspace"), "World")),
            use_local(&world),
            declare(
                &seeds,
                guarded_find(RValue::Local(world.clone()), "PlantedSeeds"),
            ),
            use_local(&seeds),
            declare(
                &pots,
                guarded_find(RValue::Local(world.clone()), "PlacedPots"),
            ),
            use_local(&pots),
            declare(
                &seeds_client,
                guarded_find(RValue::Local(seeds.clone()), "Client"),
            ),
            use_local(&seeds_client),
            declare(
                &pots_client,
                guarded_find(RValue::Local(pots.clone()), "Client"),
            ),
            use_local(&pots_client),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&world), "World");
        assert_eq!(name_of(&seeds), "plantedSeeds");
        assert_eq!(name_of(&pots), "placedPots");
        assert_eq!(name_of(&seeds_client), "plantedSeedsClient");
        assert_eq!(name_of(&pots_client), "placedPotsClient");
    }

    #[test]
    fn guarded_lookup_beats_get_descendants() {
        let world = RcLocal::default();
        let seeds = RcLocal::default();
        let index = RcLocal::default();
        let descendant = RcLocal::default();

        let loop_for = GenericFor::new(
            vec![index.clone(), descendant.clone()],
            vec![RValue::MethodCall(MethodCall::new(
                RValue::Local(seeds.clone()),
                "GetDescendants".to_string(),
                vec![],
            ))],
            Block(vec![use_local(&descendant)]),
        );

        let mut block = Block(vec![
            declare(&world, find_first_child(global("workspace"), "World")),
            use_local(&world),
            declare(
                &seeds,
                guarded_find(RValue::Local(world.clone()), "PlantedSeeds"),
            ),
            Statement::GenericFor(loop_for),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&seeds), "plantedSeeds");
    }

    #[test]
    fn guarded_lookup_strips_or_default_tail() {
        let world = RcLocal::default();
        let visual = RcLocal::default();

        let guard = guarded_find(RValue::Local(world.clone()), "Visual");
        let with_default =
            RValue::Binary(Binary::new(guard, global("workspace"), BinaryOperation::Or));

        let mut block = Block(vec![
            declare(&world, find_first_child(global("workspace"), "World")),
            use_local(&world),
            declare(&visual, with_default),
            use_local(&visual),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&visual), "visual");
    }

    #[test]
    fn guarded_dynamic_lookup_uses_child_hypernym() {
        let key = named_local("key");
        let result = RcLocal::default();

        let dynamic = RValue::Binary(Binary::new(
            global("folder"),
            RValue::MethodCall(MethodCall::new(
                global("folder"),
                "FindFirstChild".to_string(),
                vec![RValue::Local(key.clone())],
            )),
            BinaryOperation::And,
        ));

        let mut block = Block(vec![declare(&result, dynamic), use_local(&result)]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&result), "child");
    }

    #[test]
    fn dynamic_lookup_refuses_non_child_or_fallback() {
        let child_name = named_local("childName");
        let result = RcLocal::default();
        let lookup = RValue::MethodCall(MethodCall::new(
            global("workspace"),
            "FindFirstChild".to_string(),
            vec![RValue::Local(child_name)],
        ));
        let with_table_fallback =
            RValue::Binary(Binary::new(lookup, RValue::Table(Table::default()), BinaryOperation::Or));
        let mut block = Block(vec![declare(&result, with_table_fallback), use_local(&result)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&result), "v");
    }

    #[test]
    fn dynamic_lookup_allows_nil_or_fallback() {
        let child_name = named_local("childName");
        let result = RcLocal::default();
        let lookup = RValue::MethodCall(MethodCall::new(
            global("workspace"),
            "FindFirstChild".to_string(),
            vec![RValue::Local(child_name)],
        ));
        let with_nil_fallback = RValue::Binary(Binary::new(
            lookup,
            RValue::Literal(Literal::Nil),
            BinaryOperation::Or,
        ));
        let mut block = Block(vec![declare(&result, with_nil_fallback), use_local(&result)]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&result), "child");
    }

    #[test]
    fn guarded_lookup_specific_child_not_qualified() {
        let character = named_local("character");
        let part = RcLocal::default();

        let mut block = Block(vec![
            declare(
                &part,
                guarded_find(RValue::Local(character.clone()), "HumanoidRootPart"),
            ),
            use_local(&part),
            use_local(&character),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&part), "humanoidRootPart");
    }

    fn or_fallback(primary: RValue) -> RValue {
        RValue::Binary(Binary::new(primary, boolean(false), BinaryOperation::Or))
    }

    #[test]
    fn guarded_lookup_qualifies_through_or_default_tail() {
        let world = RcLocal::default();
        let seeds = RcLocal::default();
        let pots = RcLocal::default();
        let seeds_server = RcLocal::default();
        let pots_server = RcLocal::default();

        let mut block = Block(vec![
            declare(&world, find_first_child(global("workspace"), "World")),
            use_local(&world),
            declare(
                &seeds,
                guarded_find(RValue::Local(world.clone()), "PlantedSeeds"),
            ),
            use_local(&seeds),
            declare(
                &pots,
                guarded_find(RValue::Local(world.clone()), "PlacedPots"),
            ),
            use_local(&pots),
            declare(
                &seeds_server,
                or_fallback(guarded_find(RValue::Local(seeds.clone()), "Server")),
            ),
            use_local(&seeds_server),
            declare(
                &pots_server,
                or_fallback(guarded_find(RValue::Local(pots.clone()), "Server")),
            ),
            use_local(&pots_server),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&seeds_server), "plantedSeedsServer");
        assert_eq!(name_of(&pots_server), "placedPotsServer");
    }

    #[test]
    fn bare_lookup_or_fallback_is_named() {
        let remotes = named_local("remotes");
        let beanstalk = RcLocal::default();

        let lookup_or = RValue::Binary(Binary::new(
            find_first_child(RValue::Local(remotes.clone()), "Beanstalk"),
            RValue::MethodCall(MethodCall::new(
                RValue::Local(remotes.clone()),
                "WaitForChild".to_string(),
                vec![string("Beanstalk")],
            )),
            BinaryOperation::Or,
        ));

        let mut block = Block(vec![
            declare(&beanstalk, lookup_or),
            use_local(&beanstalk),
            use_local(&remotes),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&beanstalk), "beanstalk");
    }

    #[test]
    fn guarded_lookup_avoids_stutter() {
        let client_model = named_local("clientModel");
        let model = RcLocal::default();

        let lookup = RValue::Binary(Binary::new(
            RValue::Local(client_model.clone()),
            RValue::MethodCall(MethodCall::new(
                RValue::Local(client_model.clone()),
                "FindFirstChildWhichIsA".to_string(),
                vec![string("Model")],
            )),
            BinaryOperation::And,
        ));

        let mut block = Block(vec![
            declare(&model, lookup),
            use_local(&model),
            use_local(&client_model),
        ]);

        name_locals(&mut block, true);
        assert_eq!(name_of(&model), "model");
    }

    fn declare_closure_fn(param_fn: Function) -> (RcLocal, Statement) {
        let f = RcLocal::default();
        (f.clone(), declare(&f, closure_of(param_fn)))
    }

    #[test]
    fn typeof_string_guard_names_param_value() {
        let p = RcLocal::default();
        let guard = RValue::Binary(Binary::new(
            RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
            string("string"),
            BinaryOperation::NotEqual,
        ));
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            If::new(guard, Block(vec![ret(vec![])]), Block::default()).into(),
            use_local(&p),
        ]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "value");
    }

    #[test]
    fn typeof_conflict_uses_neutral_param_name() {
        let p = RcLocal::default();
        let guard = |ty: &str| {
            RValue::Binary(Binary::new(
                RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
                string(ty),
                BinaryOperation::Equal,
            ))
        };
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            If::new(
                guard("string"),
                Block(vec![use_local(&p)]),
                Block::default(),
            )
            .into(),
            If::new(
                guard("number"),
                Block(vec![use_local(&p)]),
                Block::default(),
            )
            .into(),
        ]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "value");
    }

    #[test]
    fn instance_method_receiver_names_param_instance() {
        let p = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![Statement::Call(Call::new(
            global("print"),
            vec![RValue::MethodCall(MethodCall::new(
                RValue::Local(p.clone()),
                "GetChildren".to_string(),
                vec![],
            ))],
        ))]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "instance");
    }

    #[test]
    fn isa_class_beats_instance_shape() {
        let p = RcLocal::default();
        let isa = RValue::MethodCall(MethodCall::new(
            RValue::Local(p.clone()),
            "IsA".to_string(),
            vec![string("BasePart")],
        ));
        let get = RValue::MethodCall(MethodCall::new(
            RValue::Local(p.clone()),
            "GetChildren".to_string(),
            vec![],
        ));
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            If::new(isa, Block(vec![use_local(&p)]), Block::default()).into(),
            Statement::Call(Call::new(global("print"), vec![get])),
        ]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "part");
    }

    #[test]
    fn user_id_field_alone_does_not_name_player() {
        let p = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![Statement::Call(Call::new(
            global("print"),
            vec![field(&p, "UserId")],
        ))]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
    }

    #[test]
    fn character_field_names_param_player() {
        let p = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            vec![Statement::Call(Call::new(
                global("print"),
                vec![field(&p, "Character")],
            ))],
        );
        assert_eq!(name_of(&p), "player");
    }

    #[test]
    fn standard_library_slots_name_parameters() {
        let value = RcLocal::default();
        let min = RcLocal::default();
        let max = RcLocal::default();
        let duration = RcLocal::default();
        let clamp = RValue::Index(Index::new(global("math"), string("clamp")));
        let wait = RValue::Index(Index::new(global("task"), string("wait")));
        name_param_fn(
            vec![value.clone(), min.clone(), max.clone(), duration.clone()],
            vec![
                Statement::Call(Call::new(
                    clamp,
                    vec![
                        RValue::Local(value.clone()),
                        RValue::Local(min.clone()),
                        RValue::Local(max.clone()),
                    ],
                )),
                Statement::Call(Call::new(wait, vec![RValue::Local(duration.clone())])),
            ],
        );
        assert_eq!(name_of(&value), "value");
        assert_eq!(name_of(&min), "min");
        assert_eq!(name_of(&max), "max");
        assert_eq!(name_of(&duration), "duration");
    }

    #[test]
    fn unanimous_call_sites_name_local_function_parameter() {
        let parameter = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.body = Block(vec![use_local(&parameter)]);
        let binder = RcLocal::default();
        let call = |owner: &str, key: &str| {
            Statement::Call(Call::new(
                RValue::Local(binder.clone()),
                vec![RValue::Index(Index::new(global(owner), string(key)))],
            ))
        };
        let mut block = Block(vec![
            declare(&binder, closure_of(function)),
            call("record", "PetData"),
            call("cache", "PetData"),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&parameter), "petData");
    }

    #[test]
    fn rebuilt_call_sites_do_not_veto_a_parameter_name() {
        let run = |calls: &dyn Fn(&RcLocal) -> Vec<Statement>| {
            let parameter = RcLocal::default();
            let mut function = Function::default();
            function.parameters = vec![parameter.clone()];
            function.body = Block(vec![use_local(&parameter)]);
            let binder = RcLocal::default();
            let mut block = Block(vec![declare(&binder, closure_of(function))]);
            block.0.extend(calls(&binder));
            name_locals(&mut block, true);
            name_of(&parameter)
        };
        let call = |binder: &RcLocal, arguments: Vec<RValue>, rebuilt: bool| {
            let mut call = Call::new(RValue::Local(binder.clone()), arguments);
            if rebuilt {
                call = call.reconstructed(crate::call_origins::Kind::StatementDeinline);
            }
            Statement::Call(call)
        };
        let pet = || RValue::Index(Index::new(global("record"), string("PetData")));
        let other = || RValue::Index(Index::new(global("record"), string("Other")));
        assert_eq!(run(&|f| vec![call(f, vec![pet()], false), call(f, vec![number(1.0)], false)]), "p");
        assert_eq!(run(&|f| vec![call(f, vec![pet()], false), call(f, vec![other()], true)]), "petData");
        assert_eq!(run(&|f| vec![call(f, vec![pet()], true), call(f, vec![RValue::Literal(Literal::Boolean(false))], true)]), "petData");
        assert_eq!(run(&|f| vec![call(f, vec![pet()], false), call(f, vec![other()], false)]), "p");
    }

    #[test]
    fn a_constructor_argument_does_not_rename_a_typed_parameter() {
        let parameter = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.parameter_name_hints = vec![Some("point".to_string())];
        function.body = Block(vec![use_local(&parameter)]);
        let binder = RcLocal::default();
        let vector = Call::new(RValue::Index(Index::new(global("Vector2"), string("new"))), vec![number(1.0), number(2.0)]);
        let mut block = Block(vec![
            declare(&binder, closure_of(function)),
            Statement::Call(Call::new(RValue::Local(binder), vec![RValue::Call(vector)])),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&parameter), "point");
    }

    #[test]
    fn a_parameter_passed_to_a_rebuilt_call_takes_the_helper_parameter_name() {
        for rebuilt in [true, false] {
            let helper_parameter = RcLocal::default();
            let mut helper = Function::default();
            helper.parameters = vec![helper_parameter.clone()];
            helper.body = Block(vec![ret(vec![method_call(RValue::Local(helper_parameter), "IsA", vec![string("Decal")])])]);
            let (texture, run, parameter) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
            let mut call = Call::new(RValue::Local(texture.clone()), vec![RValue::Local(parameter.clone())]);
            if rebuilt {
                call = call.reconstructed(crate::call_origins::Kind::StatementDeinline);
            }
            let mut caller = Function::default();
            caller.parameters = vec![parameter.clone()];
            caller.body = Block(vec![Statement::Call(call)]);
            let mut block = Block(vec![
                declare(&texture, closure_of(helper)),
                declare(&run, closure_of(caller)),
                use_local(&run),
            ]);

            name_locals(&mut block, true);

            assert_eq!(name_of(&parameter), if rebuilt { "decal" } else { "p" });
        }
    }

    #[test]
    fn fusion_builders_name_use_scope_and_state_reads() {
        let (scope, props) = (RcLocal::default(), RcLocal::default());
        let (use_, inner_scope, size) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut computed = Function::default();
        computed.parameters = vec![use_.clone(), inner_scope.clone()];
        computed.body = Block(vec![
            declare(&size, call(RValue::Local(use_.clone()), vec![field(&props, "Size")])),
            use_local(&inner_scope),
            ret(vec![RValue::Local(size.clone())]),
        ]);
        let (key, value, for_use) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut pairs = Function::default();
        pairs.parameters = vec![for_use.clone(), RcLocal::default(), key.clone(), value.clone()];
        pairs.body = Block(vec![
            Statement::Call(Call::new(RValue::Local(for_use.clone()), vec![RValue::Local(key.clone())])),
            use_local(&value),
        ]);
        let mut block = Block(vec![
            declare(&props, RValue::Table(crate::Table::new(vec![]))),
            Statement::MethodCall(MethodCall::new(RValue::Local(scope.clone()), "Computed".into(), vec![closure_of(computed)])),
            Statement::MethodCall(MethodCall::new(RValue::Local(scope), "ForPairs".into(), vec![RValue::Local(props), closure_of(pairs)])),
        ]);

        name_locals(&mut block, true);

        assert_eq!((name_of(&use_), name_of(&inner_scope), name_of(&size)), ("use".into(), "scope".into(), "size".into()));
        assert_eq!((name_of(&for_use), name_of(&key), name_of(&value)), ("use".into(), "key".into(), "value".into()));
    }

    #[test]
    fn a_state_read_names_the_states_current_value() {
        let named = |name: &str| RcLocal::new(crate::Local::new(Some(name.to_string())));
        let use_ = named("use");
        let (scale, text_state, value) = (named("deviceScale"), named("textState"), named("value"));
        let reads: Vec<RcLocal> = (0..3).map(|_| RcLocal::default()).collect();
        let mut block = Block(vec![
            declare(&reads[0], call(RValue::Local(use_.clone()), vec![RValue::Local(scale)])),
            declare(&reads[1], call(RValue::Local(use_.clone()), vec![RValue::Local(text_state)])),
            declare(&reads[2], call(RValue::Local(use_), vec![RValue::Local(value)])),
        ]);
        block.0.extend(reads.iter().map(use_local));

        name_locals(&mut block, true);

        assert_eq!(name_of(&reads[0]), "currentDeviceScale");
        assert_eq!(name_of(&reads[1]), "text");
        assert!(name_of(&reads[2]).starts_with('v'), "{}", name_of(&reads[2]));
    }

    #[test]
    fn fusion_builder_refuses_an_indexed_first_parameter() {
        let p = RcLocal::default();
        let mut computed = Function::default();
        computed.parameters = vec![p.clone()];
        computed.body = Block(vec![ret(vec![field(&p, "Value")])]);
        let mut block = Block(vec![Statement::MethodCall(MethodCall::new(
            global("scope"),
            "Computed".into(),
            vec![closure_of(computed)],
        ))]);

        name_locals(&mut block, true);

        assert_ne!(name_of(&p), "use");
    }

    #[test]
    fn disagreeing_call_sites_do_not_name_parameter() {
        let parameter = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.body = Block(vec![use_local(&parameter)]);
        let binder = RcLocal::default();
        let mut block = Block(vec![
            declare(&binder, closure_of(function)),
            Statement::Call(Call::new(
                RValue::Local(binder.clone()),
                vec![RValue::Index(Index::new(
                    global("record"),
                    string("PetData"),
                ))],
            )),
            Statement::Call(Call::new(
                RValue::Local(binder),
                vec![RValue::Index(Index::new(
                    global("record"),
                    string("Config"),
                ))],
            )),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&parameter), "p");
    }

    #[test]
    fn recursive_calls_do_not_veto_a_parameter_name() {
        let parameter = RcLocal::default();
        let child = RcLocal::default();
        let binder = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.body = Block(vec![
            use_local(&parameter),
            declare(&child, RValue::Index(Index::new(RValue::Local(parameter.clone()), string("child")))),
            Statement::Call(Call::new(RValue::Local(binder.clone()), vec![RValue::Local(child.clone())])),
        ]);
        let mut block = Block(vec![
            declare(&binder, closure_of(function)),
            Statement::Call(Call::new(
                RValue::Local(binder.clone()),
                vec![RValue::Index(Index::new(global("record"), string("PetData")))],
            )),
        ]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&parameter), "petData");
    }

    #[test]
    fn recursive_calls_name_a_parameter_no_other_call_names() {
        let parameter = RcLocal::default();
        let binder = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.body = Block(vec![
            use_local(&parameter),
            Statement::Call(Call::new(
                RValue::Local(binder.clone()),
                vec![RValue::Index(Index::new(global("record"), string("PetData")))],
            )),
        ]);
        let mut block = Block(vec![declare(&binder, closure_of(function))]);

        name_locals(&mut block, true);

        assert_eq!(name_of(&parameter), "petData");
    }

    #[test]
    fn reassigned_function_binder_disables_callsite_consensus() {
        let parameter = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![parameter.clone()];
        function.body = Block(vec![use_local(&parameter)]);
        let binder = RcLocal::default();
        let mut block = Block(vec![
            declare(&binder, closure_of(function)),
            Statement::Assign(Assign::new(
                vec![LValue::Local(binder.clone())],
                vec![global("other")],
            )),
            Statement::Call(Call::new(
                RValue::Local(binder),
                vec![RValue::Index(Index::new(
                    global("record"),
                    string("PetData"),
                ))],
            )),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&parameter), "p");
    }

    #[test]
    fn heartbeat_callback_param_named_dt() {
        let p = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![use_local(&p)]);
        let connect = Statement::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("RunService"), string("Heartbeat"))),
            "Connect".to_string(),
            vec![closure_of(function)],
        ));
        let mut block = Block(vec![connect]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "dt");
    }

    #[test]
    fn event_parameter_role_beats_its_store_destination() {
        for (event, expected) in [
            ("CharacterAdded", &["character"][..]), ("PlayerAdded", &["player"][..]),
            ("Triggered", &["player"][..]), ("PromptTriggered", &["prompt", "player"][..]),
        ] {
            let parameters: Vec<_> = expected.iter().map(|_| RcLocal::default()).collect();
            let mut function = Function::default();
            function.parameters = parameters.clone();
            function.body = Block(parameters.iter().map(|parameter| Assign::new(
                vec![Index::new(global("part"), string("Parent")).into()],
                vec![RValue::Local(parameter.clone())],
            ).into()).collect());
            let mut block = Block(vec![MethodCall::new(
                Index::new(global("signalOwner"), string(event)).into(),
                "Connect".into(), vec![closure_of(function)],
            ).into()]);
            name_locals(&mut block, true);
            for (parameter, expected) in parameters.iter().zip(expected) {
                assert_eq!(name_of(parameter), *expected, "{event}");
                assert_eq!(parameter.0.lock().4.name_tier, crate::NameTier::Evidence);
            }
        }
    }

    #[test]
    fn vector_dimension_is_not_a_collision_counter() {
        let a = RcLocal::default();
        let b = RcLocal::default();
        let c = RcLocal::default();
        let mut block = Block(vec![
            declare(&a, lib_call("Vector3", "new", vec![])),
            declare(&b, lib_call("Vector2", "new", vec![])),
            declare(&c, lib_call("Vector3", "new", vec![])),
            use_local(&a), use_local(&b), use_local(&c),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&a), "vector3");
        assert_eq!(name_of(&b), "vector2");
        assert_eq!(name_of(&c), "vector3_2");
    }

    #[test]
    fn input_began_callback_params_named() {
        let p = RcLocal::default();
        let p2 = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone(), p2.clone()];
        function.body = Block(vec![use_local(&p), use_local(&p2)]);
        let conn = RcLocal::default();
        let connect = RValue::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("UserInputService"), string("InputBegan"))),
            "Connect".to_string(),
            vec![closure_of(function)],
        ));
        let mut block = Block(vec![declare(&conn, connect), use_local(&conn)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "input");
        assert_eq!(name_of(&p2), "gameProcessed");
    }

    #[test]
    fn table_sort_comparator_params_named_a_b() {
        let a = RcLocal::default();
        let b = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![a.clone(), b.clone()];
        function.body = Block(vec![ret(vec![RValue::Binary(Binary::new(
            RValue::Local(a.clone()),
            RValue::Local(b.clone()),
            BinaryOperation::LessThan,
        ))])]);
        let sort = Statement::Call(Call::new(
            RValue::Index(Index::new(global("table"), string("sort"))),
            vec![global("items"), closure_of(function)],
        ));
        let mut block = Block(vec![sort]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&a), "a");
        assert_eq!(name_of(&b), "b");
    }

    #[test]
    fn unknown_event_does_not_name_callback_param() {
        let p = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![use_local(&p)]);
        let connect = Statement::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("part"), string("Changed"))),
            "Connect".to_string(),
            vec![closure_of(function)],
        ));
        let mut block = Block(vec![connect]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
    }

    fn typeof_guarded_param(ty: &str) -> (RcLocal, Block) {
        let p = RcLocal::default();
        let guard = RValue::Binary(Binary::new(
            RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
            string(ty),
            BinaryOperation::Equal,
        ));
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            If::new(guard, Block(vec![use_local(&p)]), Block::default()).into(),
            use_local(&p),
        ]);
        let (f, decl) = declare_closure_fn(function);
        (p, Block(vec![decl, use_local(&f)]))
    }

    #[test]
    fn typeof_instance_guard_names_param_instance() {
        let (p, mut block) = typeof_guarded_param("Instance");
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "instance");
    }

    #[test]
    fn typeof_function_guard_names_param_callback() {
        let (p, mut block) = typeof_guarded_param("function");
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "callback");
    }

    #[test]
    fn stepped_callback_params_named_time_dt() {
        let p = RcLocal::default();
        let p2 = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone(), p2.clone()];
        function.body = Block(vec![use_local(&p), use_local(&p2)]);
        let connect = Statement::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("RunService"), string("Stepped"))),
            "Connect".to_string(),
            vec![closure_of(function)],
        ));
        let mut block = Block(vec![connect]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "time");
        assert_eq!(name_of(&p2), "dt");
    }

    #[test]
    fn ancestry_changed_names_second_param_parent_only() {
        let p = RcLocal::default();
        let p2 = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![p.clone(), p2.clone()];
        function.body = Block(vec![use_local(&p), use_local(&p2)]);
        let connect = Statement::MethodCall(MethodCall::new(
            RValue::Index(Index::new(global("part"), string("AncestryChanged"))),
            "Connect".to_string(),
            vec![closure_of(function)],
        ));
        let mut block = Block(vec![connect]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
        assert_eq!(name_of(&p2), "parent");
    }

    #[test]
    fn heartbeat_once_and_connect_parallel_name_dt() {
        for method in ["Once", "ConnectParallel"] {
            let p = RcLocal::default();
            let mut function = Function::default();
            function.parameters = vec![p.clone()];
            function.body = Block(vec![use_local(&p)]);
            let connect = Statement::MethodCall(MethodCall::new(
                RValue::Index(Index::new(global("RunService"), string("Heartbeat"))),
                method.to_string(),
                vec![closure_of(function)],
            ));
            let mut block = Block(vec![connect]);
            name_locals(&mut block, true);
            assert_eq!(name_of(&p), "dt", "method {method}");
        }
    }

    #[test]
    fn props_beats_instance_shape() {
        let p = RcLocal::default();
        let (a, b, c) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            declare(&a, field(&p, "visible")),
            declare(&b, field(&p, "currentTabId")),
            declare(&c, field(&p, "onClose")),
            Statement::Call(Call::new(
                global("print"),
                vec![RValue::MethodCall(MethodCall::new(
                    RValue::Local(p.clone()),
                    "FindFirstChild".to_string(),
                    vec![string("X")],
                ))],
            )),
            ret(vec![create_element(vec![
                string("Frame"),
                RValue::Table(Table::default()),
            ])]),
        ]);
        let comp = RcLocal::default();
        let mut block = Block(vec![declare(&comp, closure_of(function)), use_local(&comp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "props");
    }

    #[test]
    fn instance_shape_with_typeof_scalar_stays_default() {
        let p = RcLocal::default();
        let guard = RValue::Binary(Binary::new(
            RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
            string("string"),
            BinaryOperation::Equal,
        ));
        let get_children = RValue::MethodCall(MethodCall::new(
            RValue::Local(p.clone()),
            "GetChildren".to_string(),
            vec![],
        ));
        let mut function = Function::default();
        function.parameters = vec![p.clone()];
        function.body = Block(vec![
            If::new(guard, Block(vec![use_local(&p)]), Block::default()).into(),
            Statement::Call(Call::new(global("print"), vec![get_children])),
        ]);
        let (f, decl) = declare_closure_fn(function);
        let mut block = Block(vec![decl, use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&p), "p");
    }

    fn predicate_call(callee: &str) -> RValue {
        RValue::Call(Call::new(global(callee), vec![global("x")]))
    }

    fn bool_compare(value: RValue, literal: RValue, op: BinaryOperation) -> RValue {
        RValue::Binary(Binary::new(value, literal, op))
    }

    fn index_of(base: &str, key: &str) -> RValue {
        RValue::Index(Index::new(global(base), string(key)))
    }

    #[test]
    fn predicate_is_prefix_names_subject() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(&v, predicate_call("isGraphicsDisabled")),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "graphicsDisabled");
    }

    #[test]
    fn predicate_has_prefix_names_subject() {
        let v = RcLocal::default();
        let mut block = Block(vec![declare(&v, predicate_call("hasOwner")), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "owner");
    }

    #[test]
    fn predicate_bare_verb_refused() {
        let v = RcLocal::default();
        let mut block = Block(vec![declare(&v, predicate_call("is")), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn predicate_lowercase_after_prefix_refused() {
        let v = RcLocal::default();
        let mut block = Block(vec![declare(&v, predicate_call("island")), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn predicate_keyword_stem_refused() {
        let v = RcLocal::default();
        let mut block = Block(vec![declare(&v, predicate_call("isEnd")), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn predicate_non_predicate_call_refused() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(&v, predicate_call("frobnicate")),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn predicate_local_function_callee_resolves() {
        let is_ready = RcLocal::default();
        let mut function = Function::default();
        function.name = Some("isReady".to_string());
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(&is_ready, closure_of(function)),
            declare(
                &v,
                RValue::Call(Call::new(
                    RValue::Local(is_ready.clone()),
                    vec![global("x")],
                )),
            ),
            use_local(&v),
            use_local(&is_ready),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "ready");
    }

    #[test]
    fn predicate_tuple_names_only_first() {
        let v1 = RcLocal::default();
        let v2 = RcLocal::default();
        let mut assign = Assign::new(
            vec![LValue::Local(v1.clone()), LValue::Local(v2.clone())],
            vec![predicate_call("isReady")],
        );
        assign.prefix = true;
        let mut block = Block(vec![assign.into(), use_local(&v1), use_local(&v2)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v1), "ready");
        assert_eq!(name_of(&v2), "v");
    }

    #[test]
    fn bool_field_eq_true_names_field() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Visible"),
            boolean(true),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "visible");
    }

    #[test]
    fn verb_call_get_names_subject() {
        let v = RcLocal::default();
        let call = RValue::Call(Call::new(global("getOwnPlot"), vec![]));
        let mut block = Block(vec![declare(&v, call), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "ownPlot");
    }

    #[test]
    fn verb_call_create_and_normalize() {
        let b = RcLocal::default();
        let c = RcLocal::default();
        let mut block = Block(vec![
            declare(&b, RValue::Call(Call::new(global("createButton"), vec![]))),
            declare(
                &c,
                RValue::Call(Call::new(global("normalizeContentId"), vec![global("x")])),
            ),
            use_local(&b),
            use_local(&c),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&b), "button");
        assert_eq!(name_of(&c), "contentId");
    }

    #[test]
    fn verb_call_compound_getorcreate() {
        let folder = RcLocal::default();
        let fx = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &folder,
                RValue::Call(Call::new(global("getOrCreateWorkspaceFolder"), vec![])),
            ),
            declare(
                &fx,
                RValue::Call(Call::new(global("getOrCreateFXPart"), vec![])),
            ),
            use_local(&folder),
            use_local(&fx),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&folder), "workspaceFolder");
        assert_eq!(name_of(&fx), "fxPart");
    }

    #[test]
    fn verb_call_summarize_refused() {
        let v = RcLocal::default();
        let call = RValue::Call(Call::new(global("summarizeStatus"), vec![global("x")]));
        let mut block = Block(vec![declare(&v, call), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn tween_create_named_when_receiver_is_tween_service() {
        let svc = RcLocal::default();
        let v = RcLocal::default();
        let svc_value = RValue::MethodCall(MethodCall::new(
            global("game"),
            "GetService".to_string(),
            vec![string("TweenService")],
        ));
        let create = RValue::MethodCall(MethodCall::new(
            RValue::Local(svc.clone()),
            "Create".to_string(),
            vec![global("inst"), global("info")],
        ));
        let mut block = Block(vec![
            declare(&svc, svc_value),
            declare(&v, create),
            use_local(&v),
            use_local(&svc),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&svc), "TweenService");
        assert_eq!(name_of(&v), "tween");
    }

    #[test]
    fn create_on_non_tween_service_refused() {
        let v = RcLocal::default();
        let create = RValue::MethodCall(MethodCall::new(
            global("EmiliaFBXTalkFX"),
            "Create".to_string(),
            vec![],
        ));
        let mut block = Block(vec![declare(&v, create), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn raycast_names_raycast_result() {
        let v = RcLocal::default();
        let raycast = RValue::MethodCall(MethodCall::new(
            global("workspace"),
            "Raycast".to_string(),
            vec![global("origin"), global("dir")],
        ));
        let mut block = Block(vec![declare(&v, raycast), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "raycastResult");
    }

    #[test]
    fn empty_table_with_only_index_signal_is_not_named_class() {
        let t = RcLocal::default();
        let index_assign: Statement = Assign::new(
            vec![LValue::Index(Index::new(
                RValue::Local(t.clone()),
                string("__index"),
            ))],
            vec![RValue::Local(t.clone())],
        )
        .into();
        let mut block = Block(vec![
            declare(&t, RValue::Table(Table::default())),
            index_assign,
            use_local(&t),
        ]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&t), "class");
    }

    #[test]
    fn empty_table_colon_called_named_class() {
        let t = RcLocal::default();
        let colon: Statement = Statement::MethodCall(MethodCall::new(
            RValue::Local(t.clone()),
            "DoThing".to_string(),
            vec![],
        ));
        let mut block = Block(vec![
            declare(&t, RValue::Table(Table::default())),
            colon,
            use_local(&t),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&t), "class");
    }

    #[test]
    fn empty_table_without_signal_not_class() {
        let t = RcLocal::default();
        let field_assign: Statement = Assign::new(
            vec![LValue::Index(Index::new(
                RValue::Local(t.clone()),
                string("x"),
            ))],
            vec![number(1.0)],
        )
        .into();
        let mut block = Block(vec![
            declare(&t, RValue::Table(Table::default())),
            field_assign,
            use_local(&t),
        ]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&t), "class");
    }

    #[test]
    fn single_use_empty_table_colon_call_not_class() {
        let t = RcLocal::default();
        let colon: Statement = Statement::MethodCall(MethodCall::new(
            RValue::Local(t.clone()),
            "DoThing".to_string(),
            vec![],
        ));
        let mut block = Block(vec![declare(&t, RValue::Table(Table::default())), colon]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&t), "class");
    }

    #[test]
    fn verb_call_connective_remainder_refused() {
        let a = RcLocal::default();
        let b = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &a,
                RValue::Call(Call::new(global("cloneFromNode"), vec![global("x")])),
            ),
            declare(
                &b,
                RValue::Call(Call::new(global("cloneAndPosition"), vec![global("x")])),
            ),
            use_local(&a),
            use_local(&b),
        ]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&a), "fromNode");
        assert_ne!(name_of(&b), "andPosition");
        assert!(name_of(&a).starts_with('v'), "got {}", name_of(&a));
        assert!(name_of(&b).starts_with('v'), "got {}", name_of(&b));
    }

    #[test]
    fn verb_call_noun_resembling_connective_kept() {
        let inv = RcLocal::default();
        let out = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &inv,
                RValue::Call(Call::new(global("getInventory"), vec![])),
            ),
            declare(&out, RValue::Call(Call::new(global("getOutput"), vec![]))),
            use_local(&inv),
            use_local(&out),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&inv), "inventory");
        assert_eq!(name_of(&out), "output");
    }

    #[test]
    fn verb_call_compound_without_noun_refused() {
        let v = RcLocal::default();
        let call = RValue::Call(Call::new(global("getOrCreate"), vec![]));
        let mut block = Block(vec![declare(&v, call), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_eq_false_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Locked"),
            boolean(false),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_neq_false_names_field() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Enabled"),
            boolean(false),
            BinaryOperation::NotEqual,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "enabled");
    }

    #[test]
    fn bool_field_neq_true_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Favorite"),
            boolean(true),
            BinaryOperation::NotEqual,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_neq_nil_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Parent"),
            RValue::Literal(Literal::Nil),
            BinaryOperation::NotEqual,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_eq_nil_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Color"),
            RValue::Literal(Literal::Nil),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_eq_number_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "Count"),
            number(5.0),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_non_index_lhs_refused() {
        let v = RcLocal::default();
        let cmp = bool_compare(global("count"), boolean(true), BinaryOperation::Equal);
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_field_leading_underscore_stripped() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            index_of("obj", "_isOpen"),
            boolean(true),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "isOpen");
    }

    #[test]
    fn bool_field_literal_on_left_names_field() {
        let v = RcLocal::default();
        let cmp = bool_compare(
            boolean(true),
            index_of("obj", "Visible"),
            BinaryOperation::Equal,
        );
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "visible");
    }

    #[test]
    fn bool_attribute_eq_true_names_attribute() {
        let v = RcLocal::default();
        let getattr = RValue::MethodCall(MethodCall::new(
            global("inst"),
            "GetAttribute".to_string(),
            vec![string("IsPlanted")],
        ));
        let cmp = bool_compare(getattr, boolean(true), BinaryOperation::Equal);
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "isPlanted");
    }

    #[test]
    fn bool_attribute_leading_underscore_stripped() {
        let v = RcLocal::default();
        let getattr = RValue::MethodCall(MethodCall::new(
            global("inst"),
            "GetAttribute".to_string(),
            vec![string("__StaticMode")],
        ));
        let cmp = bool_compare(getattr, boolean(true), BinaryOperation::Equal);
        let mut block = Block(vec![declare(&v, cmp), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "staticMode");
    }

    #[test]
    fn bool_compare_reassignment_not_named() {
        let v = RcLocal::default();
        let reassign = Assign::new(
            vec![LValue::Local(v.clone())],
            vec![bool_compare(
                index_of("obj", "Visible"),
                boolean(true),
                BinaryOperation::Equal,
            )],
        );
        let mut block = Block(vec![
            declare(&v, RValue::Literal(Literal::Nil)),
            reassign.into(),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn predicate_reassignment_not_named() {
        let v = RcLocal::default();
        let reassign = Assign::new(
            vec![LValue::Local(v.clone())],
            vec![predicate_call("isReady")],
        );
        let mut block = Block(vec![
            declare(&v, RValue::Literal(Literal::Nil)),
            reassign.into(),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn bool_compare_does_not_disturb_guarded_lookup() {
        let v = RcLocal::default();
        let lookup = RValue::Binary(Binary::new(
            global("x"),
            RValue::MethodCall(MethodCall::new(
                global("x"),
                "FindFirstChild".to_string(),
                vec![string("Humanoid")],
            )),
            BinaryOperation::And,
        ));
        let mut block = Block(vec![declare(&v, lookup), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "humanoid");
    }

    fn reassign(local: &RcLocal, value: RValue) -> Statement {
        let mut assign = Assign::new(vec![LValue::Local(local.clone())], vec![value]);
        assign.prefix = false;
        assign.into()
    }

    fn method_call(receiver: RValue, method: &str, args: Vec<RValue>) -> RValue {
        RValue::MethodCall(MethodCall::new(receiver, method.to_string(), args))
    }

    fn call(callee: RValue, args: Vec<RValue>) -> RValue {
        RValue::Call(Call::new(callee, args))
    }

    #[test]
    fn names_clone_connection_track() {
        let c = RcLocal::default();
        let conn = RcLocal::default();
        let track = RcLocal::default();
        let mut block = Block(vec![
            declare(&c, method_call(global("inst"), "Clone", vec![])),
            use_local(&c),
            declare(&conn, method_call(global("sig"), "Connect", vec![])),
            use_local(&conn),
            declare(
                &track,
                method_call(global("humanoid"), "LoadAnimation", vec![]),
            ),
            use_local(&track),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&c), "clone");
        assert_eq!(name_of(&conn), "connection");
        assert_eq!(name_of(&track), "track");
    }

    #[test]
    fn names_get_attribute_after_its_key_not_attribute() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &v,
                method_call(global("inst"), "GetAttribute", vec![string("OwnerId")]),
            ),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "ownerId");
    }

    #[test]
    fn names_tonumber_after_inner_field() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &v,
                call(
                    global("tonumber"),
                    vec![RValue::Index(Index::new(
                        global("config"),
                        string("PlaceId"),
                    ))],
                ),
            ),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "placeId");
    }

    #[test]
    fn tonumber_of_bare_local_or_literal_stays_default() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(&v, call(global("tonumber"), vec![number(5.0)])),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn names_bare_time_as_now() {
        let a = RcLocal::default();
        let b = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &a,
                call(
                    RValue::Index(Index::new(global("os"), string("clock"))),
                    vec![],
                ),
            ),
            use_local(&a),
            declare(&b, call(global("tick"), vec![])),
            use_local(&b),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&a), "now");
        assert_eq!(name_of(&b), "now2");
    }

    #[test]
    fn saved_clock_subtraction_base_named_last_time() {
        let saved = RcLocal::default();
        let clock = || {
            call(
                RValue::Index(Index::new(global("os"), string("clock"))),
                vec![],
            )
        };
        let mut block = Block(vec![
            declare(&saved, clock()),
            Statement::Call(Call::new(
                global("print"),
                vec![RValue::Binary(Binary::new(
                    clock(),
                    RValue::Local(saved.clone()),
                    BinaryOperation::Sub,
                ))],
            )),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&saved), "lastTime");
    }

    #[test]
    fn non_clock_subtraction_base_is_not_named_last_time() {
        let duration = RcLocal::default();
        let clock = || {
            call(
                RValue::Index(Index::new(global("os"), string("clock"))),
                vec![],
            )
        };
        let mut block = Block(vec![
            declare(&duration, number(5.0)),
            Statement::Call(Call::new(
                global("print"),
                vec![RValue::Binary(Binary::new(
                    clock(),
                    RValue::Local(duration.clone()),
                    BinaryOperation::Sub,
                ))],
            )),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&duration), "v");
    }

    #[test]
    fn multi_result_overwrite_invalidates_last_time() {
        let ignored = RcLocal::default();
        let saved = RcLocal::default();
        let clock = || {
            call(
                RValue::Index(Index::new(global("os"), string("clock"))),
                vec![],
            )
        };
        let mut block = Block(vec![
            declare(&saved, clock()),
            Statement::Assign(Assign::new(
                vec![LValue::Local(ignored), LValue::Local(saved.clone())],
                vec![RValue::Select(Select::Call(Call::new(
                    global("getState"),
                    vec![],
                )))],
            )),
            Statement::Call(Call::new(
                global("print"),
                vec![RValue::Binary(Binary::new(
                    clock(),
                    RValue::Local(saved.clone()),
                    BinaryOperation::Sub,
                ))],
            )),
        ]);
        name_locals(&mut block, true);
        assert_ne!(name_of(&saved), "lastTime");
    }

    #[test]
    fn increment_only_local_named_count() {
        let value = RcLocal::default();
        let mut block = Block(vec![
            declare(&value, number(0.0)),
            Statement::Assign(Assign::new(
                vec![LValue::Local(value.clone())],
                vec![RValue::Binary(Binary::new(
                    RValue::Local(value.clone()),
                    number(1.0),
                    BinaryOperation::Add,
                ))],
            )),
            use_local(&value),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "count");
    }

    #[test]
    fn guarded_boolean_cell_named_flag() {
        let value = RcLocal::default();
        let mut block = Block(vec![
            declare(&value, boolean(false)),
            Statement::If(If::new(
                RValue::Local(value.clone()),
                Block(vec![Statement::Assign(Assign::new(
                    vec![LValue::Local(value.clone())],
                    vec![boolean(true)],
                ))]),
                Block::default(),
            )),
            use_local(&value),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&value), "flag");
    }

    #[test]
    fn connection_map_named_from_value_and_key_roles() {
        let map = RcLocal::default();
        let event = RValue::Index(Index::new(global("button"), string("Activated")));
        let connection = RValue::MethodCall(MethodCall::new(
            event,
            "Connect".to_string(),
            vec![global("handler")],
        ));
        let mut block = Block(vec![
            declare(&map, RValue::Table(Table::default())),
            Statement::Assign(Assign::new(
                vec![LValue::Index(Index::new(
                    RValue::Local(map.clone()),
                    RValue::Index(Index::new(global("Players"), string("LocalPlayer"))),
                ))],
                vec![connection],
            )),
            use_local(&map),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&map), "connectionsByLocalPlayer");
    }

    #[test]
    fn unknown_map_key_prevents_partial_by_suffix() {
        let map = RcLocal::default();
        let connection = || {
            RValue::MethodCall(MethodCall::new(
                global("event"),
                "Connect".to_string(),
                vec![global("handler")],
            ))
        };
        let mut block = Block(vec![
            declare(&map, RValue::Table(Table::default())),
            Statement::Assign(Assign::new(
                vec![LValue::Index(Index::new(
                    RValue::Local(map.clone()),
                    RValue::Index(Index::new(global("Players"), string("LocalPlayer"))),
                ))],
                vec![connection()],
            )),
            Statement::Assign(Assign::new(
                vec![LValue::Index(Index::new(
                    RValue::Local(map.clone()),
                    call(global("getKey"), vec![]),
                ))],
                vec![connection()],
            )),
            use_local(&map),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&map), "connections");
    }

    #[test]
    fn generic_map_key_is_not_used_as_by_suffix() {
        let map = RcLocal::default();
        let key = named_local("k");
        let connection = RValue::MethodCall(MethodCall::new(
            global("event"),
            "Connect".to_string(),
            vec![global("handler")],
        ));
        let mut block = Block(vec![
            declare(&map, RValue::Table(Table::default())),
            Statement::Assign(Assign::new(
                vec![LValue::Index(Index::new(
                    RValue::Local(map.clone()),
                    RValue::Local(key),
                ))],
                vec![connection],
            )),
            use_local(&map),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&map), "connections");
    }

    #[test]
    fn pluralizer_preserves_existing_plural() {
        assert_eq!(pluralize("points").as_deref(), Some("points"));
        assert_eq!(pluralize("models").as_deref(), Some("models"));
        assert_eq!(pluralize("status").as_deref(), Some("statuses"));
    }

    #[test]
    fn names_color3_constructor() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &v,
                call(
                    RValue::Index(Index::new(global("Color3"), string("fromRGB"))),
                    vec![number(255.0), number(0.0), number(0.0)],
                ),
            ),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "color");
    }

    #[test]
    fn index_field_named_self_is_rejected() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(&v, RValue::Index(Index::new(global("t"), string("self")))),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn conditional_diamond_arm_is_not_named() {
        let v = RcLocal::default();
        let arm = |r, g, b| {
            reassign(
                &v,
                call(
                    RValue::Index(Index::new(global("Color3"), string("fromRGB"))),
                    vec![number(r), number(g), number(b)],
                ),
            )
        };
        let mut block = Block(vec![
            declare(&v, RValue::Literal(Literal::Nil)),
            Statement::If(crate::If::new(
                global("cond"),
                Block(vec![arm(255.0, 0.0, 0.0)]),
                Block(vec![arm(0.0, 255.0, 0.0)]),
            )),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn non_adjacent_diamond_arm_is_still_named() {
        let v = RcLocal::default();
        let arm = || reassign(&v, method_call(global("inst"), "Clone", vec![]));
        let mut block = Block(vec![
            declare(&v, RValue::Literal(Literal::Nil)),
            Statement::Call(Call::new(global("print"), vec![string("sep")])),
            Statement::If(crate::If::new(
                global("cond"),
                Block(vec![arm()]),
                Block(vec![arm()]),
            )),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "clone");
    }

    #[test]
    fn tostring_recurses_and_two_arg_tonumber_refused() {
        let a = RcLocal::default();
        let b = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &a,
                call(
                    global("tostring"),
                    vec![method_call(
                        global("inst"),
                        "GetAttribute",
                        vec![string("OwnerId")],
                    )],
                ),
            ),
            use_local(&a),
            declare(
                &b,
                call(global("tonumber"), vec![global("x"), number(16.0)]),
            ),
            use_local(&b),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&a), "ownerId");
        assert_eq!(name_of(&b), "v");
    }

    #[test]
    fn color3_alternate_constructor_named_color() {
        let v = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &v,
                call(
                    RValue::Index(Index::new(global("Color3"), string("fromHSV"))),
                    vec![number(0.5), number(1.0), number(1.0)],
                ),
            ),
            use_local(&v),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "color");
    }

    fn lib_call(namespace: &str, member: &str, args: Vec<RValue>) -> RValue {
        RValue::Call(Call::new(
            RValue::Index(Index::new(global(namespace), string(member))),
            args,
        ))
    }

    fn declare_and_use(local: &RcLocal, value: RValue) -> Vec<Statement> {
        vec![declare(local, value), use_local(local), use_local(local)]
    }

    fn name_decl(value: RValue) -> String {
        let v = RcLocal::default();
        let mut block = Block(declare_and_use(&v, value));
        name_locals(&mut block, true);
        name_of(&v)
    }

    #[test]
    fn method_noun_fallback_names_result() {
        let recv = || global("state");
        assert_eq!(name_decl(method_call(recv(), "Computed", vec![])), "computed");
        assert_eq!(name_decl(method_call(recv(), "NextNumber", vec![])), "number");
        assert_eq!(name_decl(method_call(recv(), "IsValid", vec![])), "isValid");
        assert_eq!(name_decl(method_call(recv(), "Length", vec![])), "length");
        assert_eq!(name_decl(method_call(recv(), "ToObjectSpace", vec![])), "objectSpace");
        assert_eq!(name_decl(method_call(recv(), "InvokeSelf", vec![])), "v");
        assert_eq!(name_decl(method_call(recv(), "FireAll", vec![])), "v");
        assert_eq!(name_decl(method_call(recv(), "andThen", vec![])), "v");
        assert_eq!(name_decl(method_call(recv(), "sub", vec![])), "v");
    }

    #[test]
    fn query_result_names_omit_search_qualifiers_without_truncating_words() {
        for (method, expected) in [
            ("FindPartOnRayWithIgnoreList", "part"),
            ("GetPlayerFromCharacter", "playerFromCharacter"),
            ("FindUserByAccountId", "user"),
            ("GetAssetsByType", "assetsByType"),
            ("GetPositionOnGround", "positionOnGround"),
            ("FindClosestPointOnPath", "closestPointOnPath"),
            ("FindRecordsWithTag", "records"),
            ("GetBypassToken", "bypassToken"),
            ("GetOnlinePlayers", "onlinePlayers"),
            ("GetPlatform", "platform"),
            ("ToWorldSpace", "worldSpace"),
            ("GetPointInWorldSpace", "pointInWorldSpace"),
        ] {
            assert_eq!(name_decl(method_call(global("api"), method, vec![])), expected, "{method}");
        }
        assert_eq!(name_decl(method_call(global("api"), "FindFirstChild", vec![string("PartOnRay")])), "partOnRay");
    }

    #[test]
    fn relation_lookup_names_from_literal_key() {
        let recv = || global("state");
        assert_eq!(
            name_decl(method_call(recv(), "KeyOf", vec![global("t"), string("InputType")])),
            "inputType"
        );
        let table = RValue::Table(Table::new(vec![(None, string("DisplayName"))]));
        assert_eq!(
            name_decl(method_call(recv(), "TKeyOf", vec![global("t"), table])),
            "displayName"
        );
        assert_eq!(
            name_decl(method_call(recv(), "ChildOf", vec![global("x"), global("y")])),
            "child"
        );
    }

    #[test]
    fn fusion_new_names_class_and_scope() {
        let (p, v, w) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let curried = RValue::Call(Call::new(
            method_call(RValue::Local(p.clone()), "New", vec![string("TextLabel")]),
            vec![RValue::Table(Table::new(vec![]))],
        ));
        let mut body = declare_and_use(
            &v,
            method_call(RValue::Local(p.clone()), "New", vec![string("Frame")]),
        );
        body.extend(declare_and_use(&w, curried));
        name_param_fn(vec![p.clone()], body);
        assert_eq!(name_of(&p), "scope");
        assert_eq!(name_of(&v), "frame");
        assert_eq!(name_of(&w), "textLabel");
    }

    #[test]
    fn require_without_path_name_is_module() {
        let p = RcLocal::default();
        let v = RcLocal::default();
        name_param_fn(
            vec![p.clone()],
            declare_and_use(
                &v,
                RValue::Call(Call::new(global("require"), vec![RValue::Local(p.clone())])),
            ),
        );
        assert_eq!(name_of(&v), "module");
        assert_eq!(name_of(&p), "moduleScript");
        let parent = RValue::Index(Index::new(global("script"), string("Parent")));
        assert_eq!(
            name_decl(RValue::Call(Call::new(global("require"), vec![parent]))),
            "parentModule"
        );
    }

    #[test]
    fn required_module_keeps_its_spelling() {
        let at = |key: &str| RValue::Index(Index::new(global("script"), string(key)));
        let require = |path: RValue| RValue::Call(Call::new(global("require"), vec![path]));
        assert_eq!(name_decl(require(at("Signal"))), "Signal");
        assert_eq!(name_decl(require(at("nameOf"))), "nameOf");
        let child = method_call(global("folder"), "WaitForChild", vec![string("Table")]);
        assert_eq!(name_decl(require(child)), "Table");
    }

    #[test]
    fn transparent_wrappers_and_verb_results() {
        let height = RValue::Index(Index::new(global("x"), string("Height")));
        assert_eq!(name_decl(lib_call("math", "floor", vec![height])), "height");
        let key = RValue::Index(Index::new(global("state"), string("Key")));
        assert_eq!(
            name_decl(RValue::Call(Call::new(global("peek"), vec![key]))),
            "key"
        );
        assert_eq!(
            name_decl(lib_call("utils", "merge", vec![global("a"), global("b")])),
            "merged"
        );
        let literal = RValue::Table(Table::new(vec![]));
        assert_eq!(name_decl(lib_call("table", "freeze", vec![literal])), "frozen");
        assert_eq!(name_decl(lib_call("table", "find", vec![global("t"), global("x")])), "index");
        assert_eq!(name_decl(lib_call("coroutine", "running", vec![])), "thread");
        assert_eq!(
            name_decl(RValue::Call(Call::new(global("getmetatable"), vec![global("t")]))),
            "metatable"
        );
        assert_eq!(
            name_decl(RValue::Call(Call::new(global("typeof"), vec![global("t")]))),
            "typeName"
        );
        assert_eq!(name_decl(lib_call("CFrame", "Angles", vec![number(0.0)])), "cframe");
        assert!(name_decl(lib_call("vector", "create", vec![number(0.0)])).starts_with("vector"));
    }

    #[test]
    fn collection_names_keep_transform_role_through_direct_and_local_values() {
        for verb in ["Serialize", "Deserialize", "Filter", "Normalize", "Encode"] {
            for via_local in [false, true] {
                let output = RcLocal::default();
                let element = RcLocal::default();
                let i = RcLocal::default();
                let transformed = lib_call("codec", verb, vec![global("input")]);
                let mut body = Vec::new();
                let value = if via_local {
                    body.push(declare(&element, transformed));
                    body.push(use_local(&element));
                    RValue::Local(element)
                } else { transformed };
                body.push(keyed_assign(&output, RValue::Local(i.clone()), value));
                name_param_fn(vec![], vec![
                    declare(&output, RValue::Table(Table::default())),
                    GenericFor::new(vec![i], vec![global("entries")], Block(body)).into(),
                    ret(vec![RValue::Local(output.clone())]),
                ]);
                assert_eq!(name_of(&output), "result", "{verb}, local={via_local}");
            }
        }
        for noun in ["part", "seed", "thread"] {
            let source = named_local(noun);
            let output = RcLocal::default();
            name_param_fn(vec![source.clone()], vec![
                declare(&output, RValue::Table(Table::default())),
                keyed_assign(&output, number(1.0), RValue::Local(source)),
                ret(vec![RValue::Local(output.clone())]),
            ]);
            assert_eq!(name_of(&output), format!("{noun}s"));
        }
    }

    #[test]
    fn polymorphic_parameter_is_not_named_by_one_branch_shape() {
        for reverse in [false, true] {
            for source_name in [None, Some("input")] {
                let p = source_name.map(named_local).unwrap_or_default();
                if let Some(name) = source_name {
                    p.0.lock().add_source_binding(crate::SourceBinding {
                        name: name.into(),
                        origin: crate::BindingOrigin::DebugLocal { prototype: 0, register: 0, start_pc: 0, end_pc: 100 },
                    });
                }
                let guard = |tag: &str| RValue::Binary(Binary::new(
                    RValue::Call(Call::new(global("typeof"), vec![RValue::Local(p.clone())])),
                    string(tag), BinaryOperation::Equal,
                ));
                let element = RcLocal::default();
                let neighbor = RcLocal::default();
                let mut branches = vec![
                    If::new(guard("table"), Block(vec![
                        GenericFor::new(vec![RcLocal::default(), element.clone()], vec![RValue::Local(p.clone())], Block(vec![
                            use_local(&element),
                            declare(&neighbor, RValue::Index(Index::new(RValue::Local(p.clone()), global("nextIndex")))),
                            use_local(&neighbor),
                        ])).into(),
                        use_local(&p),
                    ]), Block::default()).into(),
                    If::new(guard("string"), Block(vec![use_local(&p)]), Block::default()).into(),
                ];
                if reverse { branches.reverse(); }
                name_param_fn(vec![p.clone()], branches);
                assert_eq!(name_of(&p), source_name.unwrap_or("value"));
                assert_eq!(name_of(&element), "item");
                assert!(name_of(&neighbor).starts_with("item"));
            }
        }
    }

    #[test]
    fn callable_table_and_function_alternatives_keep_callback_role() {
        for alternative in ["table", "nil", "string"] {
            let param = RcLocal::default();
            let guard = |tag: &str| RValue::Binary(Binary::new(
                RValue::Call(Call::new(global("type"), vec![RValue::Local(param.clone())])),
                string(tag), BinaryOperation::Equal,
            ));
            name_param_fn(vec![param.clone()], vec![
                If::new(guard(alternative), Block(vec![use_local(&param)]), Block::default()).into(),
                If::new(guard("function"), Block(vec![use_local(&param)]), Block::default()).into(),
                Statement::Call(Call::new(RValue::Local(param.clone()), vec![])),
            ]);
            assert_eq!(name_of(&param), if alternative != "string" { "callback" } else { "value" });
        }
    }

    #[test]
    fn weak_collection_and_callsite_hints_keep_their_confidence() {
        let request = RcLocal::default();
        let requests = RcLocal::default();
        let param = RcLocal::default();
        let helper = RcLocal::default();
        let mut function = Function::default();
        function.parameters = vec![param.clone()];
        function.body = Block(vec![ret(vec![RValue::Unary(Unary::new(RValue::Local(param.clone()), UnaryOperation::Length))])]);
        let mut block = Block(vec![
            declare(&requests, RValue::Table(Table::default())),
            declare(&request, method_call(global("node"), "Request", vec![])),
            keyed_assign(&requests, number(1.0), RValue::Local(request.clone())),
            use_local(&request),
            declare(&helper, closure_of(function)),
            Statement::Call(Call::new(RValue::Local(helper), vec![RValue::Local(requests.clone())])),
            use_local(&requests),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&request), "request");
        assert_eq!(name_of(&requests), "requests");
        assert_eq!(name_of(&param), "list");
    }

    #[test]
    fn literal_repetition_names_count_through_immutable_offsets() {
        for mutated in [false, true] {
            let param = RcLocal::default();
            let base = RcLocal::default();
            let offset = RcLocal::default();
            let mut body = vec![
                declare(&base, RValue::Binary(Binary::new(RValue::Local(param.clone()), number(0.0), BinaryOperation::Or))),
            ];
            if mutated { body.push(Assign::new(vec![LValue::Local(base.clone())], vec![global("replacement")]).into()); }
            body.push(declare(&offset, RValue::Binary(Binary::new(RValue::Local(base), number(1.0), BinaryOperation::Add))));
            body.push(ret(vec![RValue::MethodCall(MethodCall::new(string("    "), "rep".into(), vec![RValue::Local(offset.clone())]))]));
            name_param_fn(vec![param.clone()], body);
            assert_eq!(name_of(&param), if mutated { "value" } else { "count" });
            assert!(name_of(&offset).starts_with('v'));
        }
        let param = RcLocal::default();
        name_param_fn(vec![param.clone()], vec![
            method_stmt(global("object"), "rep", vec![RValue::Local(param.clone())]),
        ]);
        assert_eq!(name_of(&param), "p");
    }

    #[test]
    fn buffer_size_role_reaches_scaled_capacity_but_not_reassigned_snapshots() {
        for kind in 0..4 {
            let param = RcLocal::default();
            let capacity = RcLocal::default();
            let divisor = if kind == 2 { global("factor") } else { number(0.7272727272727273) };
            let mut body = vec![declare(&capacity, RValue::Binary(Binary::new(
                RValue::Local(param.clone()), divisor, BinaryOperation::IDiv,
            )))];
            if kind == 1 { body.push(Assign::new(vec![LValue::Local(capacity.clone())], vec![number(16.0)]).into()); }
            if kind == 3 {
                param.0.lock().add_source_binding(crate::SourceBinding {
                    name: "requestedBytes".into(),
                    origin: crate::BindingOrigin::DebugLocal { prototype: 0, register: 0, start_pc: 0, end_pc: 100 },
                });
            }
            body.push(ret(vec![lib_call("buffer", "create", vec![RValue::Local(capacity)])]));
            name_param_fn(vec![param.clone()], body);
            assert_eq!(name_of(&param), match kind { 0 => "size", 3 => "requestedBytes", _ => "p" });
        }
    }

    #[test]
    fn setmetatable_object_is_self_only_in_plain_constructor() {
        let v = RcLocal::default();
        let call = || {
            RValue::Call(Call::new(
                global("setmetatable"),
                vec![RValue::Table(Table::new(vec![])), global("Class")],
            ))
        };
        name_param_fn(
            vec![],
            vec![declare(&v, call()), ret(vec![RValue::Local(v.clone())])],
        );
        assert_eq!(name_of(&v), "self");

        let root = RcLocal::default();
        let mut block = Block(vec![declare(&root, call()), ret(vec![RValue::Local(root.clone())])]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&root), "object");

        let captured = RcLocal::default();
        let mut inner = Function::default();
        inner.body = Block(vec![use_local(&captured)]);
        let mut closure = closure_of(inner);
        if let RValue::Closure(closure) = &mut closure {
            closure.upvalues.push(crate::Upvalue::Ref(captured.clone()));
        }
        let f = RcLocal::default();
        name_param_fn(
            vec![],
            vec![
                declare(&captured, call()),
                declare(&f, closure),
                use_local(&f),
                ret(vec![RValue::Local(captured.clone())]),
            ],
        );
        assert_eq!(name_of(&captured), "object");
    }

    #[test]
    fn length_named_count_unless_inlinable_temp() {
        let len = || RValue::Unary(Unary::new(global("t"), UnaryOperation::Length));
        assert_eq!(name_decl(len()), "count");
        let v = RcLocal::default();
        let mut block = Block(vec![declare(&v, len()), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "v");
    }

    #[test]
    fn checks_fields_and_setters_name_parameters() {
        let check = |condition: RValue, message: &str| Statement::Call(Call::new(global("assert"), vec![condition, string(message)]));
        let [receiver, bag, player, key, color] = std::array::from_fn(|_| RcLocal::default());
        let is_player = Call::new(member(global("Players"), "isPlayer"), vec![player.clone().into()]);
        let checked = Call::new(global("assert"), vec![bag.clone().into(), string("No bag here")]);
        let mut method = Function::default();
        method.parameters = vec![receiver.clone(), bag.clone(), player.clone(), key.clone()];
        method.body = Block(vec![
            declare(&RcLocal::default(), member(receiver.clone().into(), "_maid")),
            keyed_assign(&receiver, string("_serviceBag"), Select::Call(checked).into()),
            check(Select::Call(is_player).into(), "Bad player"),
            declare(&RcLocal::default(), Index::new(global("cache"), key.clone().into()).into()),
        ]);
        let mut setter = Function::default();
        setter.name = Some("SetColor".into());
        setter.parameters = vec![color.clone()];
        setter.body = Block(vec![use_local(&color)]);
        let f = RcLocal::default();
        let store = Assign::new(vec![LValue::Index(Index::new(global("M"), string("Init")))], vec![closure_of(method)]);
        let mut block = Block(vec![store.into(), declare(&f, closure_of(setter)), use_local(&f)]);
        name_locals(&mut block, true);
        assert_eq!([&receiver, &bag, &player, &key, &color].map(name_of), ["self", "serviceBag", "player", "key", "color"]);
        let [twice, message, left, right] = std::array::from_fn(|_| RcLocal::default());
        let both = Binary::new(left.clone().into(), right.clone().into(), BinaryOperation::And);
        name_param_fn(vec![twice.clone(), message.clone(), left.clone(), right.clone()], vec![
            check(twice.clone().into(), "No first"), check(twice.clone().into(), "No second"),
            check(message.clone().into(), "Bad thing was passed"), check(both.into(), "Bad pair"),
        ]);
        assert_eq!([&twice, &message, &left, &right].map(name_of), ["p", "p2", "p3", "p4"]);
    }

    #[test]
    fn loaded_modules_and_classes_carry_their_names() {
        let [load, maid, made, plain, part, class] = std::array::from_fn(|_| RcLocal::default());
        let call = |callee: RValue, arguments: Vec<RValue>| RValue::Call(Call::new(callee, arguments));
        let mut block = Block(vec![
            declare(&load, call(member(global("loader"), "load"), vec![global("script")])),
            declare(&maid, call(load.clone().into(), vec![string("Maid")])),
            declare(&made, call(member(maid.clone().into(), "new"), vec![])),
            declare(&plain, RValue::Closure(match closure_of(Function::default()) { RValue::Closure(closure) => closure, _ => unreachable!() })),
            declare(&part, call(plain.clone().into(), vec![string("Widget")])),
            declare(&class, Table::new(vec![]).into()),
            keyed_assign(&class, string("ClassName"), string("CameraState")),
        ]);
        for local in [&load, &maid, &made, &plain, &part, &class] {
            block.0.extend([use_local(local), use_local(local)]);
        }
        name_locals(&mut block, true);
        assert_eq!([&maid, &made, &class].map(name_of), ["Maid", "maid", "CameraState"]);
        assert_ne!(name_of(&part), "Widget");
        for (path, name) in [("@pkg/React", "React"), ("./Util/init.luau", "Util"), ("@pkg/@jsdotlua/luau-polyfill", "LuauPolyfill")] {
            assert_eq!(super::module_name_of(&string(path)).as_deref(), Some(name));
        }
    }

    #[test]
    fn raycast_argument_roles() {
        let (origin, direction) = (RcLocal::default(), RcLocal::default());
        let cast = MethodCall::new(global("workspace"), "Raycast".into(), vec![RValue::Local(origin.clone()), RValue::Local(direction.clone())]);
        name_param_fn(vec![origin.clone(), direction.clone()], vec![Statement::MethodCall(cast)]);
        assert_eq!((name_of(&origin).as_str(), name_of(&direction).as_str()), ("origin", "direction"));
    }

    #[test]
    fn boolean_set() {
        let set = RcLocal::default();
        let key = RValue::Index(Index::new(global("child"), string("Name")));
        let store = Assign::new(
            vec![LValue::Index(Index::new(RValue::Local(set.clone()), key))],
            vec![RValue::Literal(Literal::Boolean(true))],
        );
        let mut block = Block(vec![declare(&set, RValue::Table(Table::new(Vec::new()))), store.into(), use_local(&set)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&set), "nameSet");
    }

    #[test]
    fn running_extremum() {
        let extremum = |local: &RcLocal, other: RValue| -> Statement {
            Assign::new(
                vec![LValue::Local(local.clone())],
                vec![lib_call("math", "max", vec![RValue::Local(local.clone()), other])],
            )
            .into()
        };
        let x = RValue::Index(Index::new(RValue::Index(Index::new(global("part"), string("Size"))), string("X")));
        let largest = RcLocal::default();
        let mut block = Block(vec![declare(&largest, number(0.0)), extremum(&largest, x), use_local(&largest)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&largest), "maxX");

        let bounded = RcLocal::default();
        let mut block = Block(vec![declare(&bounded, number(0.0)), extremum(&bounded, number(1.0)), use_local(&bounded)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&bounded), "v");
    }

    #[test]
    fn dispatched_helpers_need_unambiguous_string_labels() {
        let key = RcLocal::default();
        let fetch = RcLocal::default();
        let shared = RcLocal::default();
        let arm = |label: &str, target: &RcLocal| {
            let cmp = Binary::new(
                RValue::Local(key.clone()),
                string(label),
                BinaryOperation::Equal,
            );
            let call = Call::new(RValue::Local(target.clone()), vec![]);
            Statement::If(If::new(
                cmp.into(),
                Block(vec![ret(vec![call.into()])]),
                Block::default(),
            ))
        };
        let mut block = Block(vec![
            declare(&fetch, closure_of(Function::default())),
            declare(&shared, closure_of(Function::default())),
            use_local(&fetch),
            arm("fetch", &fetch),
            arm("left", &shared),
            arm("right", &shared),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&fetch), "fetch");
        assert!(!matches!(name_of(&shared).as_str(), "left" | "right"));
    }

    #[test]
    fn a_sum_can_include_debits_but_a_reversed_subtraction_is_not_a_sum() {
        let update = |item: &RcLocal, left, right, op| {
            Statement::Assign(Assign::new(
                vec![LValue::Local(item.clone())],
                vec![Binary::new(left, right, op).into()],
            ))
        };
        for reversed in [true, false] {
            let sum = RcLocal::default();
            let acc = RValue::Local(sum.clone());
            let (left, right) = if reversed {
                (global("cost"), acc.clone())
            } else {
                (acc.clone(), global("cost"))
            };
            let mut block = Block(vec![
                declare(&sum, number(0.0)),
                update(&sum, acc, global("credit"), BinaryOperation::Add),
                update(&sum, left, right, BinaryOperation::Sub),
                use_local(&sum),
            ]);
            name_locals(&mut block, true);
            assert_eq!(name_of(&sum) == "total", !reversed);
        }
    }

    #[test]
    fn range_roles_do_not_overwrite_meaningful_debug_names() {
        let bound = RcLocal::default();
        let step = named_local("stride");
        step.0.lock().add_source_binding(crate::SourceBinding {
            name: "stride".into(),
            origin: crate::BindingOrigin::DebugLocal {
                prototype: 0,
                register: 1,
                start_pc: 0,
                end_pc: 100,
            },
        });
        let bind = NumericFor::new(
            number(0.0),
            RValue::Local(bound.clone()),
            RValue::Local(step.clone()),
            RcLocal::default(),
            Block::default(),
        );
        let function = Function {
            parameters: vec![bound.clone(), step.clone()],
            body: Block(vec![bind.into()]),
            ..Default::default()
        };
        let mut block = Block(vec![ret(vec![closure_of(function)])]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&bound), "limit");
        assert_eq!(name_of(&step), "stride");
    }

    #[test]
    fn indexed_element_and_accumulator() {
        let parts = named_local("parts");
        let element = RValue::Index(Index::new(RValue::Local(parts.clone()), global("i")));
        let v = RcLocal::default();
        let mut block = Block(vec![use_local(&parts), declare(&v, element), use_local(&v)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&v), "part");

        let total = RcLocal::default();
        let update = Assign::new(
            vec![LValue::Local(total.clone())],
            vec![RValue::Binary(Binary::new(
                RValue::Local(total.clone()),
                global("dt"),
                BinaryOperation::Add,
            ))],
        );
        let mut block = Block(vec![
            declare(&total, number(0.0)),
            update.into(),
            use_local(&total),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&total), "total");

        let sum = RcLocal::default();
        let update = Assign::new(
            vec![LValue::Local(sum.clone())],
            vec![RValue::Binary(Binary::new(RValue::Local(sum.clone()), global("offset"), BinaryOperation::Add))],
        );
        let zero = lib_call("vector", "create", vec![number(0.0), number(0.0), number(0.0)]);
        let mean = RcLocal::default();
        let length = RValue::Unary(Unary::new(global("points"), UnaryOperation::Length));
        let mut block = Block(vec![
            declare(&sum, zero), update.into(),
            declare(&mean, RValue::Binary(Binary::new(RValue::Local(sum.clone()), length, BinaryOperation::Div))),
            use_local(&mean),
        ]);
        name_locals(&mut block, true);
        assert_eq!((name_of(&sum).as_str(), name_of(&mean).as_str()), ("total", "average"));
    }

    #[test]
    fn type_hint_is_lowest_priority_and_temp_safe() {
        let typed = RcLocal::new(crate::Local::with_type_hint("vector".to_string()));
        let call = RValue::Call(Call::new(global("f"), vec![]));
        let mut block = Block(declare_and_use(&typed, call));
        name_locals(&mut block, true);
        assert_eq!(name_of(&typed), "vector");
        assert_eq!(typed.0.lock().4.name_tier, crate::NameTier::TypeFallback);

        let named = RcLocal::new(crate::Local::with_type_hint("vector".to_string()));
        let mut block = Block(declare_and_use(&named, lib_call("Vector3", "new", vec![])));
        name_locals(&mut block, true);
        assert_eq!(name_of(&named), "vector3");
        assert_eq!(named.0.lock().4.name_tier, crate::NameTier::Evidence);

        let getter = RcLocal::new(crate::Local::with_type_hint("vector".to_string()));
        let mut block = Block(declare_and_use(
            &getter,
            method_call(global("part"), "GetPivot", vec![]),
        ));
        name_locals(&mut block, true);
        assert_eq!(name_of(&getter), "pivot");

        let temp = RcLocal::new(crate::Local::with_type_hint("vector".to_string()));
        let mut block = Block(vec![declare(&temp, number(1.0)), use_local(&temp)]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&temp), "v");
    }

    #[test]
    fn movable_copy_temp_not_named_from_fill() {
        let outer = named_local("threads");
        let thread = named_local("thread");
        let temp = RcLocal::default();
        let mut block = Block(vec![
            use_local(&outer),
            use_local(&thread),
            declare(&temp, RValue::Local(outer.clone())),
            Statement::Call(Call::new(
                RValue::Index(Index::new(global("table"), string("insert"))),
                vec![RValue::Local(temp.clone()), RValue::Local(thread.clone())],
            )),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&temp), "v");
    }

    #[test]
    fn param_collection_record_and_object_hypernyms() {
        let (items, list, list2, data, state, object) = (
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
        );
        let (k, v) = (RcLocal::default(), RcLocal::default());
        let generic_for = GenericFor::new(
            vec![k.clone(), v.clone()],
            vec![RValue::Local(items.clone())],
            Block(vec![use_local(&k), use_local(&v)]),
        );
        let len = RValue::Unary(Unary::new(RValue::Local(list.clone()), UnaryOperation::Length));
        let insert = Statement::Call(Call::new(
            RValue::Index(Index::new(global("table"), string("insert"))),
            vec![RValue::Local(list2.clone()), number(1.0)],
        ));
        let reads = |local: &RcLocal| {
            vec![
                Statement::Call(Call::new(global("print"), vec![field(local, "Graphs")])),
                Statement::Call(Call::new(global("print"), vec![field(local, "Seeds")])),
                Statement::Call(Call::new(global("print"), vec![field(local, "LifeTime")])),
            ]
        };
        let mut body = vec![
            Statement::GenericFor(generic_for),
            Statement::Call(Call::new(global("print"), vec![len])),
            insert,
            method_stmt(RValue::Local(object.clone()), "PauseRender", vec![]),
        ];
        body.extend(reads(&data));
        body.extend(reads(&state));
        body.push(keyed_assign(&state, string("CurrentStep"), number(1.0)));
        name_param_fn(
            vec![
                items.clone(),
                list.clone(),
                list2.clone(),
                data.clone(),
                state.clone(),
                object.clone(),
            ],
            body,
        );
        assert_eq!(name_of(&items), "items");
        assert_eq!(name_of(&list), "list");
        assert_eq!(name_of(&list2), "list2");
        assert_eq!(name_of(&data), "data");
        assert_eq!(name_of(&state), "state");
        assert_eq!(name_of(&object), "object");
    }

    #[test]
    fn a_connection_is_named_after_its_event() {
        let (touched, health, moved, plain) = (RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default());
        let changed = method_call(global("humanoid"), "GetPropertyChangedSignal", vec![string("Health")]);
        let mut block = Block(vec![
            declare(&touched, method_call(RValue::Index(Index::new(global("part"), string("Touched"))), "Connect", vec![global("f")])),
            declare(&health, method_call(changed, "Connect", vec![global("f")])),
            declare(&moved, method_call(RValue::Index(Index::new(global("UserInputService"), string("TouchMoved"))), "connect", vec![global("f")])),
            declare(&plain, method_call(global("signal"), "Connect", vec![global("f")])),
            Statement::Call(Call::new(global("print"), [&touched, &health, &moved, &plain].map(|l| RValue::Local(l.clone())).to_vec())),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&touched), "touchedConnection");
        assert_eq!(name_of(&health), "healthChangedConnection");
        assert_eq!(name_of(&moved), "touchMovedConnection");
        assert_eq!(name_of(&plain), "connection");
    }

    #[test]
    fn a_keyed_getter_names_the_value_under_its_key() {
        let (config, delay, coins, plain) = (RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default());
        let get = |key: &str| RValue::Call(Call::new(
            RValue::Index(Index::new(RValue::Local(config.clone()), string("get"))),
            vec![global("ref"), string(key), number(0.0)],
        ));
        let mut block = Block(vec![
            declare(&config, RValue::Call(Call::new(global("require"), vec![global("Config")]))),
            declare(&delay, get("Transparency_Duration")),
            declare(&coins, method_call(global("ClientStatCache"), "Get", vec![string("Coins")])),
            declare(&plain, get("Value")),
            Statement::Call(Call::new(global("print"), vec![RValue::Local(delay.clone()), RValue::Local(coins.clone()), RValue::Local(plain.clone())])),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&delay), "transparencyDuration");
        assert_eq!(name_of(&coins), "coins");
        assert_ne!(name_of(&plain), "value");
    }

    #[test]
    fn a_call_through_a_member_alias_names_like_the_member() {
        let (fusion, alias, floor, outer, scope, size) =
            (RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut function = Function::default();
        function.parameters = vec![outer.clone()];
        function.body = Block(vec![
            declare(&scope, RValue::Call(Call::new(RValue::Local(alias.clone()), vec![RValue::Local(outer.clone()), RValue::Local(fusion.clone())]))),
            declare(&size, RValue::Call(Call::new(RValue::Local(floor.clone()), vec![field(&scope, "Size")]))),
            Statement::Call(Call::new(global("print"), vec![RValue::Local(scope.clone()), RValue::Local(size.clone())])),
        ]);
        let f = RcLocal::default();
        let mut block = Block(vec![
            declare(&fusion, RValue::Call(Call::new(global("require"), vec![global("FusionModule")]))),
            declare(&alias, RValue::Index(Index::new(RValue::Local(fusion.clone()), string("innerScope")))),
            declare(&floor, RValue::Index(Index::new(global("math"), string("floor")))),
            declare(&f, closure_of(function)),
            use_local(&f),
        ]);
        name_locals(&mut block, true);
        assert_eq!((name_of(&outer), name_of(&scope), name_of(&size)), ("outerScope".into(), "scope".into(), "size".into()));
    }

    #[test]
    fn saved_api_callees_preserve_argument_roles() {
        for (namespace, member, expected) in [
            (Some("buffer"), "readstring", &["buf", "offset", "count"][..]),
            (Some("buffer"), "writestring", &["buf", "offset", "str", "count"][..]),
            (Some("buffer"), "copy", &["target", "targetOffset", "source", "sourceOffset", "count"][..]),
            (Some("math"), "clamp", &["value", "min", "max"][..]),
            (Some("task"), "delay", &["duration", "callback"][..]),
            (Some("string"), "sub", &["value"][..]),
            (None, "unpack", &["list"][..]),
            (None, "require", &["moduleScript"][..]),
            (None, "error", &["message"][..]),
            (None, "pcall", &["callback"][..]),
        ] {
            let alias = RcLocal::default();
            let parameters: Vec<_> = expected.iter().map(|_| RcLocal::default()).collect();
            let callee = namespace.map_or_else(|| global(member), |namespace| {
                RValue::Index(Index::new(global(namespace), string(member)))
            });
            name_param_fn(parameters.clone(), vec![
                declare(&alias, callee),
                Statement::Call(Call::new(RValue::Local(alias), parameters.iter().cloned().map(RValue::Local).collect())),
            ]);
            assert_eq!(parameters.iter().map(name_of).collect::<Vec<_>>(), expected, "{namespace:?}.{member}");
        }
    }

    #[test]
    fn saved_api_callees_preserve_numeric_and_collection_usage() {
        for (namespace, member, name) in [("buffer", "create", "size"), ("string", "rep", "count")] {
            let (alias, parameter, amount) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
            let mut arguments = vec![RValue::Local(amount.clone())];
            if member == "rep" { arguments.insert(0, string(" ")); }
            name_param_fn(vec![parameter.clone()], vec![
                declare(&alias, RValue::Index(Index::new(global(namespace), string(member)))),
                declare(&amount, RValue::Binary(Binary::new(RValue::Local(parameter.clone()), number(1.0), BinaryOperation::Add))),
                ret(vec![RValue::Call(Call::new(RValue::Local(alias), arguments))]),
            ]);
            assert_eq!(name_of(&parameter), name);
        }
        let (alias, connections) = (RcLocal::default(), RcLocal::default());
        let mut block = Block(vec![
            declare(&alias, RValue::Index(Index::new(global("table"), string("insert")))),
            declare(&connections, RValue::Table(Table::default())),
            Statement::Call(Call::new(RValue::Local(alias.clone()), vec![
                RValue::Local(connections.clone()), method_call(global("signal"), "Connect", vec![global("callback")]),
            ])),
            use_local(&connections),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&connections), "connections");
        let Statement::Call(call) = &block[2] else { panic!() };
        assert!(matches!(&*call.value, RValue::Local(local) if local == &alias));
    }

    #[test]
    fn saved_api_roles_reject_mutation_shadowed_namespace_and_alias_chains() {
        for variant in ["reassigned", "captured_write", "shadowed_namespace", "copy"] {
            let (alias, original, namespace) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
            let parameters: Vec<_> = (0..5).map(|_| RcLocal::default()).collect();
            let mut body = vec![declare(&namespace, global("custom"))];
            body.push(declare(&original, RValue::Index(Index::new(global("buffer"), string("copy")))));
            body.push(declare(&alias, match variant {
                "shadowed_namespace" => RValue::Index(Index::new(RValue::Local(namespace), string("copy"))),
                "copy" => RValue::Local(original),
                _ => RValue::Index(Index::new(global("buffer"), string("copy"))),
            }));
            let overwrite = || Assign::new(vec![LValue::Local(alias.clone())], vec![global("replacement")]).into();
            match variant {
                "reassigned" => body.push(overwrite()),
                "captured_write" => {
                    let callback = RcLocal::default();
                    body.push(declare(&callback, RValue::Closure(Closure {
                        node_origin: Default::default(),
                        function: ByAddress(Arc::new(Mutex::new(Function {
                            body: Block(vec![overwrite()]), ..Function::default()
                        }))),
                        upvalues: vec![Upvalue::Ref(alias.clone())],
                    })));
                    body.push(use_local(&callback));
                }
                _ => {}
            }
            body.push(Statement::Call(Call::new(RValue::Local(alias.clone()), parameters.iter().cloned().map(RValue::Local).collect())));
            name_param_fn(parameters.clone(), body);
            for (parameter, role) in parameters.iter().zip(["target", "targetOffset", "source", "sourceOffset", "count"]) {
                assert_ne!(name_of(parameter), role, "{variant}");
            }
        }
    }

    #[test]
    fn captured_api_alias_keeps_outer_and_parameter_roles_distinct() {
        let (outer_target, alias, callback, target) = (
            RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
        );
        let function = Function {
            parameters: vec![target.clone()],
            body: Block(vec![
                Statement::Call(Call::new(RValue::Local(alias.clone()), vec![
                    RValue::Local(target.clone()), number(0.0), global("sourceBuffer"), number(0.0), number(1.0),
                ])),
                use_local(&outer_target),
            ]),
            ..Function::default()
        };
        let mut block = Block(vec![
            declare(&outer_target, RValue::Index(Index::new(global("state"), string("target")))),
            declare(&alias, RValue::Index(Index::new(global("buffer"), string("copy")))),
            declare(&callback, RValue::Closure(Closure {
                node_origin: Default::default(), function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: vec![Upvalue::Copy(alias), Upvalue::Ref(outer_target.clone())],
            })),
            use_local(&callback),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&outer_target), "target");
        assert_eq!(name_of(&target), "target2");
    }

    #[test]
    fn param_api_slots_and_receiver_kinds() {
        let (scope, state, buf, off, val, registry, maid, animator, isa, inst, props) = (
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
            RcLocal::default(),
        );
        let children = RcLocal::default();
        let mut inner = Function::default();
        inner.body = Block(vec![]);
        let condition = RValue::Binary(Binary::new(
            method_call(RValue::Local(isa.clone()), "IsA", vec![string("Model")]),
            method_call(RValue::Local(isa.clone()), "IsA", vec![string("Light")]),
            BinaryOperation::Or,
        ));
        let body = vec![
            Statement::Call(Call::new(global("innerScope"), vec![RValue::Local(scope.clone())])),
            Statement::Call(Call::new(global("peek"), vec![RValue::Local(state.clone())])),
            Statement::Call(Call::new(
                RValue::Index(Index::new(global("buffer"), string("writeu8"))),
                vec![
                    RValue::Local(buf.clone()),
                    RValue::Local(off.clone()),
                    RValue::Local(val.clone()),
                ],
            )),
            method_stmt(RValue::Local(registry.clone()), "RegisterType", vec![string("x")]),
            method_stmt(RValue::Local(maid.clone()), "Add", vec![closure_of(inner)]),
            method_stmt(RValue::Local(animator.clone()), "LoadAnimation", vec![global("anim")]),
            Statement::Call(Call::new(global("print"), vec![condition])),
            Statement::Call(Call::new(global("print"), vec![field(&inst, "Parent")])),
            Statement::Call(Call::new(global("print"), vec![field(&inst, "Position")])),
            Statement::Call(Call::new(
                global("print"),
                vec![RValue::Index(Index::new(
                    RValue::Local(props.clone()),
                    RValue::Local(children.clone()),
                ))],
            )),
        ];
        let mut function = Function::default();
        function.parameters = vec![
            scope.clone(),
            state.clone(),
            buf.clone(),
            off.clone(),
            val.clone(),
            registry.clone(),
            maid.clone(),
            animator.clone(),
            isa.clone(),
            inst.clone(),
            props.clone(),
        ];
        function.body = Block(body);
        let f = RcLocal::default();
        let mut block = Block(vec![
            declare(
                &children,
                RValue::Index(Index::new(global("Fusion"), string("Children"))),
            ),
            use_local(&children),
            declare(&f, closure_of(function)),
            use_local(&f),
        ]);
        name_locals(&mut block, true);
        assert_eq!(name_of(&scope), "outerScope");
        assert_eq!(name_of(&state), "state");
        assert_eq!(name_of(&buf), "buf");
        assert_eq!(name_of(&off), "offset");
        assert_eq!(name_of(&val), "value");
        assert_eq!(name_of(&registry), "registry");
        assert_eq!(name_of(&maid), "maid");
        assert_eq!(name_of(&animator), "animator");
        assert_eq!(name_of(&isa), "instance");
        assert_eq!(name_of(&inst), "instance2");
        assert_eq!(name_of(&props), "props");
    }

    #[test]
    fn has_tag_arity_distinguishes_receiver_kind() {
        let (tag, inst, tag2) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        name_param_fn(
            vec![tag.clone(), inst.clone(), tag2.clone()],
            vec![
                method_stmt(global("part"), "HasTag", vec![RValue::Local(tag.clone())]),
                method_stmt(
                    global("CollectionService"),
                    "HasTag",
                    vec![RValue::Local(inst.clone()), RValue::Local(tag2.clone())],
                ),
            ],
        );
        assert_eq!(name_of(&tag), "tag");
        assert_eq!(name_of(&inst), "instance");
        assert_eq!(name_of(&tag2), "tag2");
    }

    fn require(module: &str) -> RValue {
        call(global("require"), vec![RValue::Index(Index::new(global("script"), string(module)))])
    }

    fn member(base: RValue, key: &str) -> RValue {
        RValue::Index(Index::new(base, string(key)))
    }

    #[test]
    fn root_aliases_of_handles_keep_their_source_spelling() {
        let (fusion, children, scoped, character, humanoid, shared, inner) = (
            RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
            RcLocal::default(), RcLocal::default(), RcLocal::default(),
        );
        let mut function = Function::default();
        function.body = Block(vec![declare(&inner, member(fusion.clone().into(), "Children")), use_local(&inner)]);
        let mut block = Block(vec![
            declare(&fusion, require("Fusion")),
            declare(&children, member(fusion.clone().into(), "Children")),
            declare(&scoped, member(fusion.clone().into(), "scoped")),
            declare(&character, member(global("player"), "Character")),
            declare(&humanoid, method_call(character.clone().into(), "WaitForChild", vec![string("Humanoid")])),
            declare(&shared, method_call(global("game"), "WaitForChild", vec![string("Shared")])),
            Statement::Call(Call::new(global("run"), vec![closure_of(function)])),
        ]);
        for local in [&fusion, &children, &scoped, &character, &humanoid, &shared] {
            block.0.push(use_local(local));
        }
        name_locals(&mut block, true);
        assert_eq!(name_of(&fusion), "Fusion");
        assert_eq!(name_of(&children), "Children");
        assert_eq!(name_of(&scoped), "scoped");
        assert_eq!(name_of(&character), "character");
        assert_eq!(name_of(&humanoid), "humanoid");
        assert_eq!(name_of(&shared), "Shared");
        assert_eq!(name_of(&inner), "children");
    }

    #[test]
    fn roblox_ts_modules_and_classes_keep_their_names() {
        let [ts, react, layout, rect, icon, class, object] = std::array::from_fn(|_| RcLocal::default());
        let import = |arguments: Vec<RValue>| call(member(ts.clone().into(), "import"), [vec![global("script")], arguments].concat());
        let package = call(member(ts.clone().into(), "getModule"), vec![global("script"), string("@rbxts"), string("react-roblox")]);
        let mut text = Function::default();
        text.body = Block(vec![Return::new(vec![string("SelectTest")]).into()]);
        let metatable = RValue::Table(crate::Table(vec![(Some(string("__tostring")), closure_of(text))], Default::default(), Default::default()));
        let mut new = Function::default();
        new.body = Block(vec![
            declare(&object, call(global("setmetatable"), vec![crate::Table::default().into(), class.clone().into()])),
            Return::new(vec![Binary::new(method_call(object.clone().into(), "constructor", vec![]), object.clone().into(), BinaryOperation::Or).into()]).into(),
        ]);
        let mut class_declaration = Assign::new(vec![class.clone().into()], vec![]);
        class_declaration.prefix = true;
        let mut block = Block(vec![
            class_declaration.into(),
            declare(&ts, RValue::Index(Index::new(global("_G"), global("script")))),
            declare(&react, import(vec![member(package, "out")])),
            declare(&layout, import(vec![global("script"), string("Helpers"), string("layout.helper")])),
            declare(&rect, member(layout.clone().into(), "Rect")),
            declare(&icon, member(import(vec![global("script"), string("Surface")]), "Icon")),
            Assign::new(vec![class.clone().into()], vec![call(global("setmetatable"), vec![crate::Table::default().into(), metatable])]).into(),
            Statement::Call(Call::new(global("run"), vec![closure_of(new)])),
        ]);
        for local in [&ts, &react, &rect, &icon, &class] {
            block.0.extend([use_local(local), use_local(local)]);
        }
        name_locals(&mut block, true);
        let names = [&ts, &react, &layout, &rect, &icon, &class, &object].map(name_of);
        assert_eq!(names, ["TS", "ReactRoblox", "_layout_helper", "Rect", "Icon", "SelectTest", "self"]);
    }

    #[test]
    fn unused_declarations_are_named_for_what_they_read() {
        let (fusion, value, data) = (RcLocal::default(), RcLocal::default(), RcLocal::default());
        let mut tuple = Assign::new(
            vec![LValue::Local(RcLocal::default()), LValue::Local(value.clone())],
            vec![call(global("pair"), vec![])],
        );
        tuple.prefix = true;
        let mut function = Function::default();
        function.parameters = vec![data.clone()];
        function.body = Block(vec![
            declare(&RcLocal::default(), member(data.clone().into(), "Player")),
            declare(&RcLocal::default(), member(data.clone().into(), "G")),
            tuple.into(),
            use_local(&value),
        ]);
        let mut block = Block(vec![
            declare(&fusion, require("Fusion")),
            declare(&RcLocal::default(), member(fusion.clone().into(), "OnEvent")),
            Statement::Call(Call::new(global("run"), vec![closure_of(function)])),
        ]);
        drop((fusion, value, data));
        name_locals(&mut block, true);
        let text = block.to_string();
        assert!(text.contains("local OnEvent = Fusion.OnEvent"), "{text}");
        assert!(text.contains("local _player = p.Player"), "{text}");
        assert!(text.contains("local _g = p.G"), "{text}");
        assert!(text.contains("local _, v = pair()"), "{text}");
    }

    #[test]
    fn xpcall_loops_and_builtin_spellings() {
        let (ok, result, outer, middle, kind, alias) = (
            RcLocal::default(), RcLocal::default(), RcLocal::default(), RcLocal::default(),
            RcLocal::default(), RcLocal::default(),
        );
        let mut protected = Assign::new(
            vec![LValue::Local(ok.clone()), LValue::Local(result.clone())],
            vec![call(global("xpcall"), vec![global("work"), global("handler")])],
        );
        protected.prefix = true;
        let inner_loop = Statement::NumericFor(Box::new(NumericFor::new(
            number(1.0), number(2.0), number(1.0), middle.clone(),
            Block(vec![Statement::Call(Call::new(global("print"), vec![outer.clone().into(), middle.clone().into()]))]),
        )));
        let mut block = Block(vec![
            protected.into(),
            Statement::NumericFor(Box::new(NumericFor::new(number(1.0), number(2.0), number(1.0), outer.clone(), Block(vec![inner_loop])))),
            declare(&kind, member(global("data"), "Type")),
            declare(&alias, global("type")),
        ]);
        for local in [&ok, &result, &kind, &alias] {
            block.0.push(use_local(local));
        }
        name_locals(&mut block, true);
        assert_eq!((name_of(&ok), name_of(&result)), ("success".into(), "result".into()));
        assert_eq!((name_of(&outer), name_of(&middle)), ("i".into(), "j".into()));
        assert_eq!(name_of(&kind), "kind");
        assert_eq!(name_of(&alias), "type2");
        assert_eq!(alias.0 .0.lock().namer_stem(), Some(("type", 2)));
    }
}
