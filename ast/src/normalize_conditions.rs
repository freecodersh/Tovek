//! Normalizes boolean / condition shapes into idiomatic, source-like Luau
//! (proposal §10 and §2.4). Three independent, value-exact rewrites applied
//! bottom-up over every expression in the module (a post-order rewrite walk per
//! statement, plus a separate descent into closure bodies and nested statement
//! blocks):
//!
//! ## Part A — collapse reconstructed `IfExpression` ternaries
//!
//! ```text
//! if C then false else true   ->  not C            (always)
//! if C then true  else false  ->  C                (only if C is boolean)
//! if C then V     else false  ->  C and V          (only if C is boolean)
//! if C then true  else V      ->  C or V           (only if C is boolean)
//! ```
//!
//! The `if C then V else false` case is the §10 flagship: `return if
//! typeof(lock) == "table" then lock.IsBlocked == true else false` becomes
//! `return typeof(lock) == "table" and lock.IsBlocked == true`.
//!
//! ## Part B — value-safe `not (...)` normalization
//!
//! ```text
//! not (a == b)   ->  a ~= b                         (always — comparators are boolean)
//! not (a ~= b)   ->  a == b
//! not (not X)    ->  X                              (only if X is boolean)
//! not (a and b)  ->  not a or not b                 (De Morgan, gated for readability)
//! not (a or b)   ->  not a and not b
//! ```
//!
//! This realizes the other §10 flagship: `if not (typeof(p) == "table" and
//! #p ~= 0) then` becomes `if typeof(p) ~= "table" or #p == 0 then`.
//!
//! ## Part C — left-reassociate same-operator `and`/`or` spines (§2.4)
//!
//! ```text
//! a or (b or (c or d))   ->  ((a or b) or c) or d   (printed `a or b or c or d`)
//! ```
//!
//! Luau parses `a or b or c` left-associatively, but the decompiler builds the
//! spine right-leaning, so the formatter's right-group rule emits redundant
//! parens (`a or (b or c)`). Rotating the maximal same-operator spine leftward
//! drops those parens while reusing its storage. `and`/`or` are fully
//! associative in Lua including short-circuit and side-effect order, so this is
//! value-exact; operators are never mixed (those parens are required).
//!
//! ## Why this is correct (and why it does NOT use `flatten_guards::negate`)
//!
//! Every rewrite preserves the concrete *value*, not merely truthiness, so it is
//! safe in value context as well as condition context:
//!
//! * The `and`/`or` collapses are gated on `C` being provably boolean
//!   ([`crate::binary::is_boolean`]). With `C ∈ {true, false}`, `if C then V else
//!   false` and `C and V` agree on both branches (the falsy branch yields the
//!   literal `false` either way); a non-boolean `C` could make `C and V` surface
//!   `C`'s own falsy value (e.g. `nil`) where the ternary yields `false`, so we
//!   refuse it. `if C then false else true -> not C` needs no gate because `not`
//!   already booleanizes.
//! * De Morgan `not (a and b) ≡ not a or not b` is an exact Lua identity (both
//!   sides are always boolean). We build the negated operands with literal `not`
//!   wrapping via the recursive [`normalize_not`] — NOT via
//!   `flatten_guards::negate`, which strips `not (not X) -> X` *unconditionally*
//!   and would de-booleanize a non-boolean `X` in value context (`not (not 0)` is
//!   `true`, but `0` is not). The double-`not` strip here is gated on
//!   `is_boolean(X)` for exactly that reason.
//! * Relational operators (`< <= > >=`) are flipped only when both operands are
//!   proven non-NaN, because `a >= b` differs from `not (a < b)` if either side
//!   is NaN. The opt-in `assume_no_nan` mode deliberately relaxes that gate for
//!   source-like output when callers accept the semantic tradeoff. This pass
//!   still avoids `reduce`/`reduce_condition`, whose unconditional flips are not
//!   safe in the default mode, and runs before `recover_guard_continue`.
//!
//! Rewrites are positional (operands keep their order; `and`/`or` short-circuit
//! exactly like the ternary), so no side-effect / evaluation-order analysis is
//! needed. Each Part A collapse removes an `IfExpression`; Part B strips one
//! boolean-operator level per recursion — so a single post-order pass converges
//! with no fixpoint loop.

use rustc_hash::FxHashSet;

mod writes;
use writes::{FunctionWrites, WriteIndex};

use crate::{
    binary::is_boolean, Binary, BinaryOperation, Block, IfExpression,
    LValue, Literal, RValue, RcLocal, Statement, Traverse, Unary, UnaryOperation,
};

#[derive(Clone, Default)]
struct NonNanFacts {
    locals: FxHashSet<RcLocal>,
    allow_if_expressions: bool,
}

impl NonNanFacts {
    fn proves(&self, value: &RValue) -> bool {
        proves_non_nan(value, &self.locals)
    }
}

fn record_non_nan_assignments(
    statement: &Statement,
    facts: &mut NonNanFacts,
    usage: &FunctionWrites<'_>,
) {
    let Statement::Assign(assign) = statement else {
        return;
    };
    let additions: Vec<_> = assign
        .left
        .iter()
        .zip(&assign.right)
        .filter_map(|(left, right)| {
            let LValue::Local(local) = left else {
                return None;
            };
            (usage.single(local) && facts.proves(right))
                .then(|| local.clone())
        })
        .collect();
    for left in &assign.left {
        if let LValue::Local(local) = left {
            facts.locals.remove(local);
        }
    }
    for local in additions {
        facts.locals.insert(local);
    }
}

fn proves_non_nan(value: &RValue, locals: &FxHashSet<RcLocal>) -> bool {
    match value {
        RValue::Literal(Literal::Number(number)) => !number.is_nan(),
        RValue::Local(local) => locals.contains(local),
        RValue::Unary(unary) if unary.operation == UnaryOperation::Negate => {
            proves_non_nan(&unary.value, locals)
        }
        _ => false,
    }
}

/// See module docs. Walks `block`, every nested block, and every closure body.
pub fn normalize_conditions(block: &mut Block) {
    normalize_conditions_with_options(block, false);
}

pub fn normalize_conditions_with_options(block: &mut Block, assume_no_nan: bool) {
    normalize_with_style(block, assume_no_nan, true);
}

/// Normalize value/boolean semantics without introducing expression-form
/// conditionals. Existing IfExpression nodes still retain their exact semantics.
pub fn normalize_for_statement_output(block: &mut Block, assume_no_nan: bool) {
    normalize_with_style(block, assume_no_nan, false);
}

fn normalize_with_style(block: &mut Block, assume_no_nan: bool, allow_if_expressions: bool) {
    let mut works = Vec::new();
    crate::functions::each_ref(block, |body| works.push(Work::of(body)));
    if !works.iter().any(|work| work.rewrites) {
        return;
    }
    let asks = works.iter().any(|work| work.asks);
    let index = if asks { WriteIndex::new(block) } else { None };
    let normalize = |body: &mut Block| {
        let usage = if asks { FunctionWrites::new(body, index.as_ref()) } else { FunctionWrites::Unasked };
        normalize_block(body, assume_no_nan, &NonNanFacts { allow_if_expressions, ..Default::default() }, &usage);
    };
    if crate::functions::unshared(block) {
        let mut works = works.iter();
        crate::functions::each(block, |body, _| if works.next().is_some_and(|work| work.rewrites) { normalize(body) });
    } else {
        crate::functions::marked(block, |_| true).each_inner_first(block, |body, _| normalize(body));
    }
}

#[derive(Default)]
struct Work {
    rewrites: bool,
    asks: bool,
}

impl Work {
    fn of(body: &Block) -> Self {
        fn asks(value: &RValue) -> bool {
            let operand = |value: &RValue| matches!(value, RValue::Literal(_) | RValue::Local(_) | RValue::Unary(_) | RValue::IfExpression(_));
            match value {
                RValue::Unary(unary) => unary.operation == UnaryOperation::Not && asks(&unary.value),
                RValue::IfExpression(select) => asks(&select.condition) || asks(&select.then_value) || asks(&select.else_value),
                RValue::Binary(binary) if is_relational(binary.operation) => operand(&binary.left) && operand(&binary.right),
                RValue::Binary(binary) => matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
                    && (asks(&binary.left) || asks(&binary.right)),
                _ => false,
            }
        }
        let mut work = Self::default();
        body.any_statement(&mut |statement| {
            crate::functions::values(statement, &mut |value| match value {
                RValue::IfExpression(select) => {
                    work.rewrites = true;
                    work.asks |= asks(&select.condition);
                }
                RValue::Unary(unary) if unary.operation == UnaryOperation::Not => {
                    work.rewrites = true;
                    work.asks |= asks(&unary.value);
                }
                RValue::Binary(binary) => {
                    work.rewrites |= matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
                        || matches!(&*binary.left, RValue::Literal(_));
                }
                _ => {}
            });
            work.asks
        });
        work
    }
}

fn normalize_block(
    block: &mut Block,
    assume_no_nan: bool,
    incoming_facts: &NonNanFacts,
    usage: &FunctionWrites<'_>,
) {
    let mut facts = incoming_facts.clone();
    for statement in &mut block.0 {
        normalize_in_statement(statement, assume_no_nan, &facts, usage);
        record_non_nan_assignments(statement, &mut facts, usage);
    }
}

fn normalize_in_statement(
    statement: &mut Statement,
    assume_no_nan: bool,
    facts: &NonNanFacts,
    usage: &FunctionWrites<'_>,
) {
    match statement {
        Statement::If(r#if) => {
            normalize_block(&mut r#if.then_block.lock(), assume_no_nan, facts, usage);
            normalize_block(&mut r#if.else_block.lock(), assume_no_nan, facts, usage);
        }
        Statement::While(r#while) => {
            normalize_block(&mut r#while.block.lock(), assume_no_nan, facts, usage)
        }
        Statement::Repeat(repeat) => {
            normalize_block(&mut repeat.block.lock(), assume_no_nan, facts, usage)
        }
        Statement::NumericFor(numeric_for) => {
            let mut body_facts = facts.clone();
            if usage.single(&numeric_for.counter) {
                body_facts.locals.insert(numeric_for.counter.clone());
            }
            normalize_block(
                &mut numeric_for.block.lock(),
                assume_no_nan,
                &body_facts,
                usage,
            )
        }
        Statement::GenericFor(generic_for) => {
            normalize_block(&mut generic_for.block.lock(), assume_no_nan, facts, usage)
        }
        _ => {}
    }

    normalize_expression_roots(statement, assume_no_nan, facts);
}

fn normalize_expression(
    value: &mut RValue,
    assume_no_nan: bool,
    facts: &NonNanFacts,
) -> Option<BinaryOperation> {
    if let RValue::Binary(binary) = value
        && matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
    {
        let operation = binary.operation;
        let left = normalize_expression(&mut binary.left, assume_no_nan, facts);
        let right = normalize_expression(&mut binary.right, assume_no_nan, facts);
        if left != Some(operation) {
            finish_spine(&mut binary.left, left);
        }
        if right != Some(operation) {
            finish_spine(&mut binary.right, right);
        }
        if !is_boolean_and_true_or(binary)
            && !(facts.allow_if_expressions && is_exact_inverted_ternary(binary))
        {
            return Some(operation);
        }
        if left == Some(operation) {
            finish_spine(&mut binary.left, left);
        }
        if right == Some(operation) {
            finish_spine(&mut binary.right, right);
        }
    } else {
        normalize_expression_roots(value, assume_no_nan, facts);
    }
    normalize_node(value, assume_no_nan, facts);
    None
}

fn normalize_expression_roots(
    owner: &mut impl Traverse,
    assume_no_nan: bool,
    facts: &NonNanFacts,
) {
    owner.visit_lvalues_mut(&mut |lvalue| {
        normalize_expression_roots(lvalue, assume_no_nan, facts);
        true
    });
    owner.visit_rvalues_mut(&mut |value| {
        let pending = normalize_expression(value, assume_no_nan, facts);
        finish_spine(value, pending);
        true
    });
}

fn finish_spine(value: &mut RValue, operation: Option<BinaryOperation>) {
    let Some(operation) = operation else { return; };
    let RValue::Binary(binary) = std::mem::replace(value, RValue::Literal(Literal::Nil)) else {
        unreachable!("only logical binary spines are deferred");
    };
    *value = reassociate_left(binary, operation);
}

fn normalize_node(rvalue: &mut RValue, assume_no_nan: bool, facts: &NonNanFacts) {
    match rvalue {
        RValue::IfExpression(_) => {
            let RValue::IfExpression(if_expr) =
                std::mem::replace(rvalue, RValue::Literal(Literal::Nil))
            else {
                unreachable!()
            };
            *rvalue = collapse_if_expression(if_expr, assume_no_nan, facts);
        }
        RValue::Unary(unary) if unary.operation == UnaryOperation::Not => {
            let RValue::Unary(unary) = std::mem::replace(rvalue, RValue::Literal(Literal::Nil))
            else {
                unreachable!()
            };
            *rvalue = normalize_not(*unary.value, assume_no_nan, facts);
        }
        RValue::Binary(binary) if is_boolean_and_true_or(binary) => {
            let RValue::Binary(binary) = std::mem::replace(rvalue, RValue::Literal(Literal::Nil))
            else {
                unreachable!()
            };
            *rvalue = collapse_boolean_and_true_or(binary);
        }
        RValue::Binary(binary) if facts.allow_if_expressions && is_exact_inverted_ternary(binary) => {
            let RValue::Binary(binary) = std::mem::replace(rvalue, RValue::Literal(Literal::Nil))
            else {
                unreachable!()
            };
            *rvalue = inverted_ternary(binary);
        }
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) =>
        {
            let operation = binary.operation;
            let RValue::Binary(binary) = std::mem::replace(rvalue, RValue::Literal(Literal::Nil))
            else {
                unreachable!()
            };
            *rvalue = reassociate_left(binary, operation);
        }
        _ => {}
    }
    normalize_comparison_order(rvalue);
}

fn is_boolean_and_true_or(binary: &Binary) -> bool {
    if binary.operation != BinaryOperation::Or {
        return false;
    }
    let RValue::Binary(and) = &*binary.left else {
        return false;
    };
    and.operation == BinaryOperation::And
        && matches!(&*and.right, RValue::Literal(Literal::Boolean(true)))
        && gives_true(&and.left)
}

fn gives_true(value: &RValue) -> bool {
    is_boolean(value) || match value {
        RValue::Binary(Binary { operation: BinaryOperation::And, right, .. }) => gives_true(right),
        RValue::Binary(Binary { operation: BinaryOperation::Or, left, right, .. }) => gives_true(left) && gives_true(right),
        _ => false,
    }
}

fn collapse_boolean_and_true_or(binary: Binary) -> RValue {
    let RValue::Binary(and) = *binary.left else {
        unreachable!()
    };
    Binary::new(*and.left, *binary.right, BinaryOperation::Or).into()
}

fn is_guaranteed_truthy(value: &RValue) -> bool {
    matches!(
        value,
        RValue::Literal(
            Literal::Boolean(true)
            | Literal::Number(_)
            | Literal::String(_)
            | Literal::Vector(..)
            | Literal::VectorD(..),
        ) | RValue::Table(_)
            | RValue::Closure(_)
    )
}

fn is_exact_inverted_ternary(binary: &Binary) -> bool {
    if binary.operation != BinaryOperation::Or {
        return false;
    }
    let RValue::Binary(and) = &*binary.left else {
        return false;
    };
    and.operation == BinaryOperation::And
        && matches!(&*and.left, RValue::Unary(unary) if unary.operation == UnaryOperation::Not)
        && is_guaranteed_truthy(&and.right)
}

fn inverted_ternary(binary: Binary) -> RValue {
    let RValue::Binary(and) = *binary.left else {
        unreachable!()
    };
    let RValue::Unary(not) = *and.left else {
        unreachable!()
    };
    IfExpression::new(*not.value, *binary.right, *and.right).into()
}

fn reassociate_left(binary: Binary, operation: BinaryOperation) -> RValue {
    let mut result = RValue::Binary(binary);
    let mut cursor = &mut result;
    loop {
        let rotate = match cursor {
            RValue::Binary(node) if node.operation == operation => {
                matches!(&*node.right, RValue::Binary(right) if right.operation == operation)
            }
            _ => break,
        };
        if rotate {
            let RValue::Binary(mut parent) = std::mem::replace(cursor, Literal::Nil.into()) else {
                unreachable!()
            };
            let RValue::Binary(mut child) = std::mem::replace(&mut *parent.right, Literal::Nil.into()) else {
                unreachable!()
            };
            std::mem::swap(&mut parent.right, &mut child.left);
            *child.left = RValue::Binary(parent);
            *cursor = RValue::Binary(child);
        } else {
            let RValue::Binary(node) = cursor else { unreachable!() };
            node.node_origin = Default::default();
            cursor = &mut node.left;
        }
    }
    result
}

#[cfg(test)]
fn reassociate_left_reference(binary: Binary, operation: BinaryOperation) -> RValue {
    let mut operands = Vec::new();
    collect_spine(RValue::Binary(binary), operation, &mut operands);

    let mut iter = operands.into_iter();
    let first = iter.next().expect("spine has at least one operand");
    iter.fold(first, |acc, next| Binary::new(acc, next, operation).into())
}

#[cfg(test)]
fn collect_spine(rvalue: RValue, operation: BinaryOperation, operands: &mut Vec<RValue>) {
    let mut pending = vec![rvalue];
    while let Some(value) = pending.pop() {
        match value {
            RValue::Binary(binary) if binary.operation == operation => {
                pending.push(*binary.right);
                pending.push(*binary.left);
            }
            other => operands.push(other),
        }
    }
}

fn collapse_if_expression(
    if_expr: IfExpression,
    assume_no_nan: bool,
    facts: &NonNanFacts,
) -> RValue {
    let IfExpression {
        condition,
        then_value,
        else_value,
        ..
    } = if_expr;
    let condition = *condition;
    let then_value = *then_value;
    let else_value = *else_value;

    let then_true = is_bool_lit(&then_value, true);
    let then_false = is_bool_lit(&then_value, false);
    let else_true = is_bool_lit(&else_value, true);
    let else_false = is_bool_lit(&else_value, false);

    if then_false && else_true {
        return normalize_not(condition, assume_no_nan, facts);
    }
    if then_true && else_false && is_boolean(&condition) {
        return condition;
    }
    if else_false && is_boolean(&condition) {
        return Binary::new(condition, then_value, BinaryOperation::And).into();
    }
    if then_true && is_boolean(&condition) {
        return Binary::new(condition, else_value, BinaryOperation::Or).into();
    }

    IfExpression::new(condition, then_value, else_value).into()
}

fn normalize_not(inner: RValue, assume_no_nan: bool, facts: &NonNanFacts) -> RValue {
    match inner {
        RValue::Binary(binary) if binary.operation == BinaryOperation::Equal => {
            Binary::new(*binary.left, *binary.right, BinaryOperation::NotEqual).into()
        }
        RValue::Binary(binary) if binary.operation == BinaryOperation::NotEqual => {
            Binary::new(*binary.left, *binary.right, BinaryOperation::Equal).into()
        }
        RValue::Binary(binary)
            if is_relational(binary.operation)
                && (assume_no_nan
                    || (facts.proves(&binary.left) && facts.proves(&binary.right))) =>
        {
            Binary::new(
                *binary.left,
                *binary.right,
                relational_complement(binary.operation),
            )
            .into()
        }
        RValue::Literal(Literal::Boolean(b)) => RValue::Literal(Literal::Boolean(!b)),
        RValue::Unary(unary)
            if unary.operation == UnaryOperation::Not && is_boolean(&unary.value) =>
        {
            *unary.value
        }
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) =>
        {
            let mut value = RValue::Binary(binary);
            if !negate_if_simplifying(&mut value, assume_no_nan, facts) {
                negate_without_simplification(&mut value);
            }
            value
        }
        other => Unary::new(other, UnaryOperation::Not).into(),
    }
}

fn negate_if_simplifying(value: &mut RValue, assume_no_nan: bool, facts: &NonNanFacts) -> bool {
    #[cfg(test)]
    NEGATION_GATE_VISITS.with(|visits| visits.set(visits.get() + 1));
    if let RValue::Binary(binary) = value
        && matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
    {
        let left = negate_if_simplifying(&mut binary.left, assume_no_nan, facts);
        let right = negate_if_simplifying(&mut binary.right, assume_no_nan, facts);
        if !left && !right { return false; }
        if !left { negate_without_simplification(&mut binary.left); }
        if !right { negate_without_simplification(&mut binary.right); }
        binary.operation = if binary.operation == BinaryOperation::And { BinaryOperation::Or }
            else { BinaryOperation::And };
        binary.node_origin = Default::default();
        return true;
    }
    if !negation_simplifies(value, assume_no_nan, facts) { return false; }
    *value = normalize_not(std::mem::replace(value, Literal::Nil.into()), assume_no_nan, facts);
    true
}

fn negate_without_simplification(value: &mut RValue) {
    *value = match std::mem::replace(value, Literal::Nil.into()) {
        RValue::Literal(Literal::Boolean(value)) => Literal::Boolean(!value).into(),
        other => Unary::new(other, UnaryOperation::Not).into(),
    };
}

#[cfg(test)]
thread_local! { static NEGATION_GATE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
fn normalize_not_reference(inner: RValue, assume_no_nan: bool, facts: &NonNanFacts) -> RValue {
    match inner {
        RValue::Binary(binary) if binary.operation == BinaryOperation::Equal => {
            Binary::new(*binary.left, *binary.right, BinaryOperation::NotEqual).into()
        }
        RValue::Binary(binary) if binary.operation == BinaryOperation::NotEqual => {
            Binary::new(*binary.left, *binary.right, BinaryOperation::Equal).into()
        }
        RValue::Binary(binary)
            if is_relational(binary.operation)
                && (assume_no_nan
                    || (facts.proves(&binary.left) && facts.proves(&binary.right))) =>
        {
            Binary::new(
                *binary.left,
                *binary.right,
                relational_complement(binary.operation),
            )
            .into()
        }
        RValue::Literal(Literal::Boolean(b)) => RValue::Literal(Literal::Boolean(!b)),
        RValue::Unary(unary)
            if unary.operation == UnaryOperation::Not && is_boolean(&unary.value) =>
        {
            *unary.value
        }
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
                && (negation_simplifies(&binary.left, assume_no_nan, facts)
                    || negation_simplifies(&binary.right, assume_no_nan, facts)) =>
        {
            let flipped = if binary.operation == BinaryOperation::And {
                BinaryOperation::Or
            } else {
                BinaryOperation::And
            };
            let left = normalize_not_reference(*binary.left, assume_no_nan, facts);
            let right = normalize_not_reference(*binary.right, assume_no_nan, facts);
            Binary::new(left, right, flipped).into()
        }
        other => Unary::new(other, UnaryOperation::Not).into(),
    }
}

fn negation_simplifies(x: &RValue, assume_no_nan: bool, facts: &NonNanFacts) -> bool {
    #[cfg(test)]
    NEGATION_GATE_VISITS.with(|visits| visits.set(visits.get() + 1));
    match x {
        RValue::Unary(unary) if unary.operation == UnaryOperation::Not => is_boolean(&unary.value),
        RValue::Binary(binary)
            if matches!(
                binary.operation,
                BinaryOperation::Equal | BinaryOperation::NotEqual
            ) =>
        {
            true
        }
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) =>
        {
            negation_simplifies(&binary.left, assume_no_nan, facts)
                || negation_simplifies(&binary.right, assume_no_nan, facts)
        }
        RValue::Binary(binary) if is_relational(binary.operation) => {
            assume_no_nan || (facts.proves(&binary.left) && facts.proves(&binary.right))
        }
        _ => false,
    }
}

fn is_relational(operation: BinaryOperation) -> bool {
    matches!(
        operation,
        BinaryOperation::LessThan
            | BinaryOperation::LessThanOrEqual
            | BinaryOperation::GreaterThan
            | BinaryOperation::GreaterThanOrEqual
    )
}

fn relational_complement(operation: BinaryOperation) -> BinaryOperation {
    match operation {
        BinaryOperation::LessThan => BinaryOperation::GreaterThanOrEqual,
        BinaryOperation::LessThanOrEqual => BinaryOperation::GreaterThan,
        BinaryOperation::GreaterThan => BinaryOperation::LessThanOrEqual,
        BinaryOperation::GreaterThanOrEqual => BinaryOperation::LessThan,
        _ => unreachable!("relational_complement requires a relational operator"),
    }
}

fn swapped_comparison(operation: BinaryOperation) -> Option<BinaryOperation> {
    Some(match operation {
        BinaryOperation::Equal | BinaryOperation::NotEqual => operation,
        BinaryOperation::LessThan => BinaryOperation::GreaterThan,
        BinaryOperation::LessThanOrEqual => BinaryOperation::GreaterThanOrEqual,
        BinaryOperation::GreaterThan => BinaryOperation::LessThan,
        BinaryOperation::GreaterThanOrEqual => BinaryOperation::LessThanOrEqual,
        _ => return None,
    })
}

fn normalize_comparison_order(value: &mut RValue) {
    let RValue::Binary(binary) = value else {
        return;
    };
    if !matches!(&*binary.left, RValue::Literal(_)) || matches!(&*binary.right, RValue::Literal(_))
    {
        return;
    }
    let Some(operation) = swapped_comparison(binary.operation) else {
        return;
    };
    std::mem::swap(&mut binary.left, &mut binary.right);
    binary.operation = operation;
}

fn is_bool_lit(value: &RValue, expected: bool) -> bool {
    matches!(value, RValue::Literal(Literal::Boolean(b)) if *b == expected)
}

#[cfg(test)]
mod tests {
    use super::{normalize_conditions, normalize_conditions_with_options};
    use crate::{
        Assign, Binary, BinaryOperation, Block, Call, Global, IfExpression, Index, LValue, Literal,
        Local, MethodCall, RValue, RcLocal, Return, Statement, Unary, UnaryOperation,
    };

    fn local(name: &str) -> RcLocal {
        RcLocal::new(Local::new(Some(name.to_string())))
    }

    fn lv(local: &RcLocal) -> RValue {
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

    fn boolean(value: bool) -> RValue {
        RValue::Literal(Literal::Boolean(value))
    }

    fn nil() -> RValue {
        RValue::Literal(Literal::Nil)
    }

    fn field(receiver: &RcLocal, key: &str) -> RValue {
        RValue::Index(Index::new(lv(receiver), string(key)))
    }

    fn eq(a: RValue, b: RValue) -> RValue {
        Binary::new(a, b, BinaryOperation::Equal).into()
    }

    fn ne(a: RValue, b: RValue) -> RValue {
        Binary::new(a, b, BinaryOperation::NotEqual).into()
    }

    fn lt(a: RValue, b: RValue) -> RValue {
        Binary::new(a, b, BinaryOperation::LessThan).into()
    }

    fn and(a: RValue, b: RValue) -> RValue {
        Binary::new(a, b, BinaryOperation::And).into()
    }

    fn or(a: RValue, b: RValue) -> RValue {
        Binary::new(a, b, BinaryOperation::Or).into()
    }

    fn not(a: RValue) -> RValue {
        Unary::new(a, UnaryOperation::Not).into()
    }

    fn if_expr(condition: RValue, then_value: RValue, else_value: RValue) -> RValue {
        RValue::IfExpression(IfExpression::new(condition, then_value, else_value))
    }

    fn ret(value: RValue) -> Statement {
        Return::new(vec![value]).into()
    }

    fn assign_field(receiver: &RcLocal, key: &str, value: RValue) -> Statement {
        Assign::new(
            vec![LValue::Index(Index::new(lv(receiver), string(key)))],
            vec![value],
        )
        .into()
    }

    fn render(statement: Statement) -> String {
        let mut block = Block(vec![statement]);
        normalize_conditions(&mut block);
        block.to_string()
    }

    fn render_assuming_no_nan(statement: Statement) -> String {
        let mut block = Block(vec![statement]);
        normalize_conditions_with_options(&mut block, true);
        block.to_string()
    }

    #[derive(Clone, Debug)]
    enum TestValue {
        Nil,
        Boolean(bool),
        Number(f64),
        String(Vec<u8>),
    }

    fn test_value_eq(left: &TestValue, right: &TestValue) -> bool {
        match (left, right) {
            (TestValue::Nil, TestValue::Nil) => true,
            (TestValue::Boolean(left), TestValue::Boolean(right)) => left == right,
            (TestValue::Number(left), TestValue::Number(right)) => {
                left.to_bits() == right.to_bits()
            }
            (TestValue::String(left), TestValue::String(right)) => left == right,
            _ => false,
        }
    }

    fn lua_equal(left: &TestValue, right: &TestValue) -> bool {
        match (left, right) {
            (TestValue::Nil, TestValue::Nil) => true,
            (TestValue::Boolean(left), TestValue::Boolean(right)) => left == right,
            (TestValue::Number(left), TestValue::Number(right)) => left == right,
            (TestValue::String(left), TestValue::String(right)) => left == right,
            _ => false,
        }
    }

    fn truthy(value: &TestValue) -> bool {
        !matches!(value, TestValue::Nil | TestValue::Boolean(false))
    }

    fn eval(value: &RValue, environment: &[(RcLocal, TestValue)]) -> TestValue {
        match value {
            RValue::Local(local) => environment
                .iter()
                .find(|(candidate, _)| candidate == local)
                .map(|(_, value)| value.clone())
                .expect("truth-table local missing from environment"),
            RValue::Literal(Literal::Nil) => TestValue::Nil,
            RValue::Literal(Literal::Boolean(value)) => TestValue::Boolean(*value),
            RValue::Literal(Literal::Number(value)) => TestValue::Number(*value),
            RValue::Literal(Literal::String(value)) => TestValue::String(value.clone()),
            RValue::Unary(unary) if unary.operation == UnaryOperation::Not => {
                TestValue::Boolean(!truthy(&eval(&unary.value, environment)))
            }
            RValue::Unary(unary) if unary.operation == UnaryOperation::Negate => {
                let TestValue::Number(value) = eval(&unary.value, environment) else {
                    panic!("numeric truth-table negation received a non-number")
                };
                TestValue::Number(-value)
            }
            RValue::Binary(binary) if binary.operation == BinaryOperation::And => {
                let left = eval(&binary.left, environment);
                if truthy(&left) {
                    eval(&binary.right, environment)
                } else {
                    left
                }
            }
            RValue::Binary(binary) if binary.operation == BinaryOperation::Or => {
                let left = eval(&binary.left, environment);
                if truthy(&left) {
                    left
                } else {
                    eval(&binary.right, environment)
                }
            }
            RValue::Binary(binary)
                if matches!(
                    binary.operation,
                    BinaryOperation::Equal | BinaryOperation::NotEqual
                ) =>
            {
                let equal = lua_equal(
                    &eval(&binary.left, environment),
                    &eval(&binary.right, environment),
                );
                TestValue::Boolean(if binary.operation == BinaryOperation::Equal {
                    equal
                } else {
                    !equal
                })
            }
            RValue::Binary(binary) if binary.operation.is_comparator() => {
                let TestValue::Number(left) = eval(&binary.left, environment) else {
                    panic!("relational truth-table operand is not numeric")
                };
                let TestValue::Number(right) = eval(&binary.right, environment) else {
                    panic!("relational truth-table operand is not numeric")
                };
                let result = match binary.operation {
                    BinaryOperation::LessThan => left < right,
                    BinaryOperation::LessThanOrEqual => left <= right,
                    BinaryOperation::GreaterThan => left > right,
                    BinaryOperation::GreaterThanOrEqual => left >= right,
                    _ => unreachable!(),
                };
                TestValue::Boolean(result)
            }
            RValue::IfExpression(if_expression) => {
                if truthy(&eval(&if_expression.condition, environment)) {
                    eval(&if_expression.then_value, environment)
                } else {
                    eval(&if_expression.else_value, environment)
                }
            }
            other => panic!("unsupported truth-table expression: {other:?}"),
        }
    }

    fn assert_ternary_domain_preserved(input: RValue, locals: &[RcLocal]) {
        assert!(locals.len() <= 4);
        let before = input.clone();
        let mut block = Block(vec![ret(input)]);
        normalize_conditions(&mut block);
        let Statement::Return(output) = &block.0[0] else {
            unreachable!()
        };
        let after = &output.values[0];
        let domain = [
            TestValue::Nil,
            TestValue::Boolean(false),
            TestValue::Number(7.0),
        ];

        for mut case in 0..3usize.pow(locals.len() as u32) {
            let mut environment = Vec::with_capacity(locals.len());
            for local in locals {
                environment.push((local.clone(), domain[case % 3].clone()));
                case /= 3;
            }
            let before_value = eval(&before, &environment);
            let after_value = eval(after, &environment);
            assert!(
                test_value_eq(&before_value, &after_value),
                "truth table mismatch for {environment:?}: before={before_value:?}, after={after_value:?}; expression={after:?}"
            );
        }
    }

    #[test]
    fn exhaustive_truth_table_for_value_sensitive_rules() {
        let a = local("a");
        let b = local("b");
        let c = local("c");

        assert_ternary_domain_preserved(
            if_expr(eq(lv(&a), lv(&b)), eq(lv(&b), lv(&c)), boolean(false)),
            &[a.clone(), b.clone(), c.clone()],
        );
        assert_ternary_domain_preserved(
            or(and(not(lv(&a)), number(1.0)), lv(&b)),
            &[a.clone(), b.clone()],
        );
        assert_ternary_domain_preserved(
            or(and(not(lv(&a)), boolean(true)), lv(&b)),
            &[a.clone(), b.clone()],
        );
        assert_ternary_domain_preserved(
            not(and(eq(lv(&a), lv(&b)), ne(lv(&b), lv(&c)))),
            &[a, b, c],
        );
    }

    #[test]
    fn exhaustive_nan_table_keeps_default_relational_negation_exact() {
        let a = local("a");
        let b = local("b");
        let before = not(lt(lv(&a), lv(&b)));
        let mut block = Block(vec![ret(before.clone())]);
        normalize_conditions(&mut block);
        let Statement::Return(output) = &block.0[0] else {
            unreachable!()
        };
        let after = &output.values[0];
        let numbers = [f64::NAN, -1.0, 0.0, 1.0];
        for left in numbers {
            for right in numbers {
                let environment = vec![
                    (a.clone(), TestValue::Number(left)),
                    (b.clone(), TestValue::Number(right)),
                ];
                assert!(test_value_eq(
                    &eval(&before, &environment),
                    &eval(after, &environment)
                ));
            }
        }
    }

    #[test]
    fn comparator_then_value_else_false_becomes_and() {
        let p = local("p");
        let cond = eq(
            Call::new(global("typeof"), vec![lv(&p)]).into(),
            string("number"),
        );
        let then = Binary::new(lv(&p), number(1.0), BinaryOperation::GreaterThanOrEqual).into();
        assert_eq!(
            render(ret(if_expr(cond, then, boolean(false)))),
            "return typeof(p) == \"number\" and p >= 1"
        );
    }

    #[test]
    fn and_chain_of_comparators_else_false_becomes_and() {
        let p = local("p");
        let cond = and(
            eq(
                Call::new(global("typeof"), vec![lv(&p)]).into(),
                string("number"),
            ),
            Binary::new(lv(&p), number(1.0), BinaryOperation::GreaterThanOrEqual).into(),
        );
        let then = Binary::new(lv(&p), number(6.0), BinaryOperation::LessThanOrEqual).into();
        assert_eq!(
            render(ret(if_expr(cond, then, boolean(false)))),
            "return typeof(p) == \"number\" and p >= 1 and p <= 6"
        );
    }

    #[test]
    fn then_true_else_false_becomes_condition() {
        let a = local("a");
        let b = local("b");
        assert_eq!(
            render(ret(if_expr(
                eq(lv(&a), lv(&b)),
                boolean(true),
                boolean(false)
            ))),
            "return a == b"
        );
    }

    #[test]
    fn then_false_else_true_becomes_not_even_for_nonboolean() {
        let p = local("p");
        assert_eq!(
            render(ret(if_expr(lv(&p), boolean(false), boolean(true)))),
            "return not p"
        );
    }

    #[test]
    fn then_false_else_true_flips_equality() {
        let a = local("a");
        let b = local("b");
        assert_eq!(
            render(ret(if_expr(
                eq(lv(&a), lv(&b)),
                boolean(false),
                boolean(true)
            ))),
            "return a ~= b"
        );
    }

    #[test]
    fn comparator_then_true_else_value_becomes_or() {
        let x = local("x");
        let v = local("v");
        assert_eq!(
            render(ret(if_expr(ne(lv(&x), nil()), boolean(true), lv(&v)))),
            "return x ~= nil or v"
        );
    }

    #[test]
    fn refuses_nonboolean_condition_else_false() {
        let p = local("p");
        let market_frame_visible =
            RValue::Index(Index::new(field(&p, "_marketFrame"), string("Visible")));
        let then = or(market_frame_visible, boolean(false));
        assert_eq!(
            render(ret(if_expr(
                field(&p, "_marketFrame"),
                then,
                boolean(false)
            ))),
            "return if p._marketFrame then p._marketFrame.Visible or false else false"
        );
    }

    #[test]
    fn refuses_plain_local_condition_else_false() {
        let p = local("p");
        let v = local("v3");
        assert_eq!(
            render(ret(if_expr(lv(&p), lv(&v), boolean(false)))),
            "return if p then v3 else false"
        );
    }

    #[test]
    fn refuses_else_nil_value_context() {
        let a = local("a");
        let b = local("b");
        let v = local("v");
        assert_eq!(
            render(ret(if_expr(eq(lv(&a), lv(&b)), lv(&v), nil()))),
            "return if a == b then v else nil"
        );
    }

    #[test]
    fn refuses_call_condition_else_false() {
        let v = local("v");
        let cond = Call::new(global("isReady"), vec![]).into();
        assert_eq!(
            render(ret(if_expr(cond, lv(&v), boolean(false)))),
            "return if isReady() then v else false"
        );
    }

    #[test]
    fn demorgan_not_equality_or_flips_to_and_notequal() {
        let p5 = local("p5");
        assert_eq!(
            render(ret(not(or(
                eq(lv(&p5), number(2.0)),
                eq(lv(&p5), number(3.0))
            )))),
            "return p5 ~= 2 and p5 ~= 3"
        );
    }

    #[test]
    fn demorgan_not_notequal_and_flips_to_equal_or() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        assert_eq!(
            render(ret(not(and(ne(lv(&a), lv(&b)), ne(lv(&c), lv(&d)))))),
            "return a == b or c == d"
        );
    }

    #[test]
    fn demorgan_flagship_typeof_table_length() {
        let p = local("p");
        let typeof_table = eq(
            Call::new(global("typeof"), vec![lv(&p)]).into(),
            string("table"),
        );
        let len_ne_zero = ne(
            Unary::new(lv(&p), UnaryOperation::Length).into(),
            number(0.0),
        );
        assert_eq!(
            render(ret(not(and(typeof_table, len_ne_zero)))),
            "return typeof(p) ~= \"table\" or #p == 0"
        );
    }

    #[test]
    fn demorgan_folds_negated_boolean_literal_operand() {
        let a = local("a");
        let b = local("b");
        assert_eq!(
            render(ret(not(and(eq(lv(&a), lv(&b)), boolean(true))))),
            "return a ~= b or false"
        );
    }

    #[test]
    fn not_equality_flips() {
        let a = local("a");
        let b = local("b");
        assert_eq!(render(ret(not(eq(lv(&a), lv(&b))))), "return a ~= b");
    }

    #[test]
    fn refuses_relational_flip_nan_safety() {
        let a = local("a");
        let b = local("b");
        assert_eq!(render(ret(not(lt(lv(&a), lv(&b))))), "return not (a < b)");
    }

    #[test]
    fn flips_relational_when_both_operands_are_proven_non_nan() {
        assert_eq!(
            render(ret(not(lt(number(1.0), number(2.0))))),
            "return 1 >= 2"
        );
    }

    #[test]
    fn one_non_nan_operand_is_not_enough() {
        let x = local("x");
        assert_eq!(
            render(ret(not(lt(lv(&x), number(2.0))))),
            "return not (x < 2)"
        );
    }

    #[test]
    fn length_is_not_non_nan_without_primitive_type_proof() {
        let value = local("value");
        let length = Unary::new(lv(&value), UnaryOperation::Length).into();
        assert_eq!(
            render(ret(not(lt(length, number(0.0))))),
            "return not (#value < 0)"
        );
    }

    #[test]
    fn mutable_standard_library_global_is_not_non_nan_proof() {
        let huge = RValue::Index(Index::new(global("math"), string("huge")));
        assert_eq!(
            render(ret(not(lt(huge, number(0.0))))),
            "return not (math.huge < 0)"
        );
    }

    #[test]
    fn single_assignment_non_nan_propagates_to_relational() {
        let x = local("x");
        let mut declaration = Assign::new(vec![LValue::Local(x.clone())], vec![number(5.0)]);
        declaration.prefix = true;
        let mut block = Block(vec![
            Statement::Assign(declaration),
            ret(not(lt(lv(&x), number(10.0)))),
        ]);
        normalize_conditions(&mut block);
        assert_eq!(block.to_string(), "local x = 5\nreturn x >= 10");
    }

    #[test]
    fn later_assignment_does_not_prove_earlier_use_non_nan() {
        let x = local("x");
        let mut assignment = Assign::new(vec![LValue::Local(x.clone())], vec![number(1.0)]);
        assignment.prefix = false;
        let mut block = Block(vec![
            ret(not(lt(lv(&x), number(0.0)))),
            Statement::Assign(assignment),
        ]);

        normalize_conditions(&mut block);

        assert_eq!(block.to_string(), "return not (x < 0)\nx = 1");
    }

    #[test]
    fn branch_assignment_does_not_prove_post_branch_use() {
        let condition = local("condition");
        let x = local("x");
        let assignment: Statement =
            Assign::new(vec![LValue::Local(x.clone())], vec![number(1.0)]).into();
        let branch: Statement =
            crate::If::new(lv(&condition), Block(vec![assignment]), Block::default()).into();
        let mut block = Block(vec![branch, ret(not(lt(lv(&x), number(0.0))))]);

        normalize_conditions(&mut block);

        assert!(block.to_string().ends_with("return not (x < 0)"));
    }

    #[test]
    fn assume_no_nan_flag_flips_unknown_relational() {
        let x = local("x");
        let y = local("y");
        assert_eq!(
            render_assuming_no_nan(ret(not(lt(lv(&x), lv(&y))))),
            "return x >= y"
        );
    }

    #[test]
    fn literal_left_comparison_is_swapped_exactly() {
        let x = local("x");
        assert_eq!(render(ret(lt(number(5.0), lv(&x)))), "return x > 5");
    }

    #[test]
    fn inverted_truthy_and_or_becomes_if_expression() {
        let condition = local("condition");
        let fallback = local("fallback");
        assert_eq!(
            render(ret(or(
                and(not(lv(&condition)), number(1.0)),
                lv(&fallback),
            ))),
            "return if condition then fallback else 1"
        );
    }

    #[test]
    fn boolean_and_true_or_collapses_before_inverted_ternary() {
        let a = local("a");
        let b = local("b");
        let fallback = local("fallback");
        assert_eq!(
            render(ret(or(
                and(not(eq(lv(&a), lv(&b))), boolean(true)),
                lv(&fallback),
            ))),
            "return a ~= b or fallback"
        );
    }

    #[test]
    fn isa_is_not_assumed_boolean_without_receiver_type() {
        let instance = local("instance");
        let fallback = local("fallback");
        let is_part = MethodCall::new(lv(&instance), "IsA".into(), vec![string("Part")]).into();
        assert_eq!(
            render(ret(or(and(is_part, boolean(true)), lv(&fallback),))),
            "return instance:IsA(\"Part\") and true or fallback"
        );
    }

    #[test]
    fn nonboolean_and_true_or_is_not_collapsed() {
        let value = local("value");
        let fallback = local("fallback");
        assert_eq!(
            render(ret(or(and(lv(&value), boolean(true)), lv(&fallback),))),
            "return value and true or fallback"
        );
    }

    #[test]
    fn inverted_and_or_refuses_falsy_middle_value() {
        let condition = local("condition");
        let fallback = local("fallback");
        assert_eq!(
            render(ret(or(
                and(not(lv(&condition)), boolean(false)),
                lv(&fallback),
            ))),
            "return not condition and false or fallback"
        );
    }

    #[test]
    fn refuses_relational_inside_disjunction() {
        let stock = local("stock");
        let ge = Binary::new(lv(&stock), number(1.0), BinaryOperation::GreaterThanOrEqual).into();
        let eq_neg = eq(lv(&stock), number(-1.0));
        assert_eq!(
            render(ret(not(or(ge, eq_neg)))),
            "return not (stock >= 1) and stock ~= -1"
        );
    }

    #[test]
    fn leaves_plain_field_guard_unchanged() {
        let p = local("p");
        assert_eq!(
            render(ret(not(and(lv(&p), field(&p, "Parent"))))),
            "return not (p and p.Parent)"
        );
    }

    #[test]
    fn double_not_strip_only_when_boolean() {
        let a = local("a");
        let b = local("b");
        assert_eq!(render(ret(not(not(eq(lv(&a), lv(&b)))))), "return a == b");
    }

    #[test]
    fn double_not_kept_when_nonboolean() {
        let p = local("p");
        assert_eq!(render(ret(not(not(lv(&p))))), "return not not p");
    }

    #[test]
    fn collapses_inside_assignment_field() {
        let v = local("v");
        let a = local("a");
        let b = local("b");
        let v2 = local("v2");
        assert_eq!(
            render(assign_field(
                &v,
                "IsVisible",
                if_expr(eq(lv(&a), lv(&b)), lv(&v2), boolean(false))
            )),
            "v.IsVisible = a == b and v2"
        );
    }

    #[test]
    fn collapses_if_statement_condition() {
        let c = local("c");
        let d = local("d");
        let stmt: Statement = crate::If::new(
            if_expr(eq(lv(&c), lv(&d)), boolean(false), boolean(true)),
            Block(vec![Return::new(vec![]).into()]),
            Block(vec![]),
        )
        .into();
        assert_eq!(render(stmt), "if c ~= d then\n\treturn\nend");
    }

    #[test]
    fn idempotent_on_second_run() {
        let p = local("p");
        let input = ret(not(or(eq(lv(&p), number(2.0)), eq(lv(&p), number(3.0)))));
        let mut block = Block(vec![input]);
        normalize_conditions(&mut block);
        let once = block.to_string();
        normalize_conditions(&mut block);
        assert_eq!(once, block.to_string());
        assert_eq!(once, "return p ~= 2 and p ~= 3");
    }

    #[test]
    fn nested_if_expression_in_arm() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let inner = if_expr(eq(lv(&c), lv(&d)), boolean(true), boolean(false));
        let outer = if_expr(eq(lv(&a), lv(&b)), inner, boolean(false));
        assert_eq!(render(ret(outer)), "return a == b and c == d");
    }

    #[test]
    fn refuses_then_nil() {
        let a = local("a");
        let b = local("b");
        let v = local("v");
        assert_eq!(
            render(ret(if_expr(eq(lv(&a), lv(&b)), nil(), lv(&v)))),
            "return if a == b then nil else v"
        );
    }

    #[test]
    fn refuses_then_false_else_value() {
        let a = local("a");
        let b = local("b");
        let v = local("v");
        assert_eq!(
            render(ret(if_expr(eq(lv(&a), lv(&b)), boolean(false), lv(&v)))),
            "return if a == b then false else v"
        );
    }

    #[test]
    fn normalizes_inside_while_condition() {
        let a = local("a");
        let b = local("b");
        let stmt: Statement = crate::While::new(
            not(eq(lv(&a), lv(&b))),
            Block(vec![Return::new(vec![]).into()]),
        )
        .into();
        assert!(
            render(stmt).starts_with("while a ~= b do"),
            "while condition not normalized"
        );
    }

    #[test]
    fn normalizes_inside_for_loop_body() {
        let a = local("a");
        let b = local("b");
        let body = vec![ret(if_expr(
            eq(lv(&a), lv(&b)),
            boolean(true),
            boolean(false),
        ))];
        let stmt: Statement =
            crate::GenericFor::new(vec![local("x")], vec![global("pairs")], Block(body)).into();
        assert!(
            render(stmt).contains("return a == b"),
            "for-loop body not normalized"
        );
    }

    #[test]
    fn normalizes_inside_closure_body() {
        use crate::{Closure, Function};
        use by_address::ByAddress;
        use parking_lot::Mutex;
        use triomphe::Arc;

        let a = local("a");
        let b = local("b");
        let function = Arc::new(Mutex::new(Function {
            body: Block(vec![ret(if_expr(
                eq(lv(&a), lv(&b)),
                boolean(false),
                boolean(true),
            ))]),
            ..Function::default()
        }));
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(function),
            upvalues: vec![],
        });
        let mut block = Block(vec![Call::new(global("print"), vec![closure]).into()]);
        normalize_conditions(&mut block);
        assert!(
            block.to_string().contains("return a ~= b"),
            "closure body not normalized: {}",
            block
        );
    }

    #[test]
    fn reassociates_or_spine_depth3_drops_all_parens() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let spine = or(lv(&a), or(lv(&b), or(lv(&c), lv(&d))));
        assert_eq!(render(ret(spine)), "return a or b or c or d");
    }

    #[test]
    fn reassociates_and_spine_depth3_drops_all_parens() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let spine = and(lv(&a), and(lv(&b), and(lv(&c), lv(&d))));
        assert_eq!(render(ret(spine)), "return a and b and c and d");
    }

    #[test]
    fn left_leaning_or_spine_is_unchanged_and_unparenthesized() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let spine = or(or(lv(&a), lv(&b)), lv(&c));
        assert_eq!(render(ret(spine)), "return a or b or c");
    }

    #[test]
    fn mixed_and_or_keeps_required_parens() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        assert_eq!(
            render(ret(and(lv(&a), or(lv(&b), lv(&c))))),
            "return a and (b or c)"
        );
    }

    #[test]
    fn or_of_and_groups_does_not_flatten_across_operators() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        assert_eq!(
            render(ret(or(and(lv(&a), lv(&b)), and(lv(&c), lv(&d))))),
            "return a and b or c and d"
        );
    }

    #[test]
    fn and_spine_with_nested_or_operand_keeps_or_parens() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let spine = and(lv(&a), and(lv(&b), or(lv(&c), lv(&d))));
        assert_eq!(render(ret(spine)), "return a and b and (c or d)");
    }

    #[test]
    fn corpus_typeof_number_huge_drops_inner_parens() {
        let p = local("p");
        let math = local("math");
        let typeof_number = eq(
            Call::new(global("typeof"), vec![lv(&p)]).into(),
            string("number"),
        );
        let p_eq_p = eq(lv(&p), lv(&p));
        let neg_huge: RValue = Unary::new(field(&math, "huge"), UnaryOperation::Negate).into();
        let p_gt_neg_huge = Binary::new(lv(&p), neg_huge, BinaryOperation::GreaterThan).into();
        let inner = and(p_eq_p, p_gt_neg_huge);
        let p_lt_huge = Binary::new(lv(&p), field(&math, "huge"), BinaryOperation::LessThan).into();
        let spine = and(typeof_number, and(inner, p_lt_huge));
        assert_eq!(
            render(ret(spine)),
            "return typeof(p) == \"number\" and p == p and p > -math.huge and p < math.huge"
        );
    }

    #[test]
    fn reassociation_is_idempotent() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let input = ret(or(lv(&a), or(lv(&b), or(lv(&c), lv(&d)))));
        let mut block = Block(vec![input]);
        normalize_conditions(&mut block);
        let once = block.to_string();
        normalize_conditions(&mut block);
        assert_eq!(once, block.to_string());
        assert_eq!(once, "return a or b or c or d");
    }

    #[test]
    fn reassociation_composes_with_demorgan() {
        let a = local("a");
        let b = local("b");
        let c = local("c");
        let d = local("d");
        let e = local("e");
        let f = local("f");
        let spine = or(
            eq(lv(&a), lv(&b)),
            or(eq(lv(&c), lv(&d)), eq(lv(&e), lv(&f))),
        );
        assert_eq!(
            render(ret(not(spine))),
            "return a ~= b and c ~= d and e ~= f"
        );
    }

    #[test]
    fn bottom_up_demorgan_matches_legacy_shape_and_full_origins() {
        use crate::{node_origins, Traverse};
        fn expression(seed: &mut u64, depth: usize, locals: &[RcLocal]) -> RValue {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let choice = *seed;
            if depth == 0 {
                return match choice % 7 {
                    0 => boolean(false), 1 => boolean(true), 2 => nil(),
                    3 => number(f64::NAN), 4 => number(2.0),
                    _ => lv(&locals[(choice >> 32) as usize % locals.len()]),
                };
            }
            let left = expression(seed, depth - 1, locals);
            let right = expression(seed, depth - 1, locals);
            let mut value = match choice % 12 {
                0..=2 => and(left, right), 3..=5 => or(left, right),
                6 => eq(left, right), 7 => ne(left, right), 8 => lt(left, right),
                9 => not(left), 10 => if_expr(left, boolean(true), right),
                _ => Call::new(global("observe"), vec![left, right]).into(),
            };
            if let Some(origin) = node_origins::value_mut(&mut value) {
                *origin = node_origins::Origin::input(node_origins::Input {
                    function: "demorgan_differential".into(), block: (choice >> 32) as usize,
                    statement: choice as usize, value: Some(depth),
                });
                let data = origin.0.as_mut().unwrap();
                data.inlined = choice & 1 != 0;
                data.cloned = choice & 2 != 0;
                data.incomplete = choice & 4 != 0;
                if choice & 8 != 0 { data.synthesized = Some("test_origin"); }
            }
            value
        }
        type Snapshot = Option<(Vec<std::sync::Arc<node_origins::Input>>, bool, bool, bool, Option<&'static str>)>;
        fn origins(value: &RValue, out: &mut Vec<Snapshot>) {
            if let Some(origin) = node_origins::value(value) {
                out.push(origin.0.as_ref().map(|data| (data.inputs.clone(), data.inlined,
                    data.cloned, data.incomplete, data.synthesized)));
            }
            value.visit_rvalues(&mut |child| { origins(child, out); true });
        }
        let locals = [local("a"), local("b")];
        for seed in 1..=512u64 {
            for assume_no_nan in [false, true] {
                let facts = super::NonNanFacts {
                    locals: [locals[1].clone()].into_iter().collect(), ..Default::default()
                };
                let expected = super::normalize_not_reference(expression(&mut seed.clone(), 5, &locals), assume_no_nan, &facts);
                let actual = super::normalize_not(expression(&mut seed.clone(), 5, &locals), assume_no_nan, &facts);
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "seed {seed}, nan {assume_no_nan}");
                let (mut expected_origins, mut actual_origins) = (Vec::new(), Vec::new());
                origins(&expected, &mut expected_origins);
                origins(&actual, &mut actual_origins);
                assert_eq!(actual_origins, expected_origins, "seed {seed}, origins");
            }
        }
    }

    #[test]
    fn refused_demorgan_keeps_every_existing_operand_box() {
        use crate::Traverse;
        fn boxes(value: &RValue, out: &mut std::collections::BTreeSet<usize>) {
            value.visit_rvalues(&mut |child| {
                out.insert(child as *const RValue as usize); boxes(child, out); true
            });
        }
        let input = and(or(boolean(false), global("a")), and(global("b"), boolean(true)));
        let mut before = Default::default();
        boxes(&input, &mut before);
        let actual = super::normalize_not(input, false, &Default::default());
        let mut after = Default::default();
        boxes(&actual, &mut after);
        assert!(before.is_subset(&after));
        assert_eq!(after.len(), before.len() + 1, "only the outer not wrapper is new");
        assert_eq!(actual.to_string(), "not ((false or a) and (b and true))");
    }

    #[test]
    fn demorgan_gate_visits_grow_linearly_with_a_leading_comparator() {
        std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
            for count in [64, 256, 1024] {
                let mut input = eq(global("subject"), number(1.0));
                for _ in 0..count { input = and(input, global("condition")); }
                super::NEGATION_GATE_VISITS.with(|visits| visits.set(0));
                let expected = super::normalize_not_reference(input.clone(), false, &Default::default());
                let legacy_visits = super::NEGATION_GATE_VISITS.with(|visits| visits.get());
                super::NEGATION_GATE_VISITS.with(|visits| visits.set(0));
                let actual = super::normalize_not(input, false, &Default::default());
                let visits = super::NEGATION_GATE_VISITS.with(|visits| visits.get());
                assert_eq!(actual, expected);
                assert!(legacy_visits >= count * count / 2);
                assert!(visits <= count * 4 + 4, "{count} operands visited {visits} nodes");
            }
        }).unwrap().join().unwrap();
    }

    #[test]
    fn deferred_spines_match_original_postorder_rewrites() {
        use crate::Traverse;
        fn expression(seed: &mut u64, depth: usize, locals: &[RcLocal]) -> RValue {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let choice = (*seed >> 32) as usize;
            if depth == 0 {
                return match choice % 5 {
                    0 => boolean(false),
                    1 => boolean(true),
                    2 => nil(),
                    _ => lv(&locals[choice % locals.len()]),
                };
            }
            let a = expression(seed, depth - 1, locals);
            let b = expression(seed, depth - 1, locals);
            match choice % 10 {
                0 | 1 => and(a, b),
                2 | 3 => or(a, b),
                4 => not(a),
                5 => eq(a, b),
                6 => if_expr(a, boolean(true), b),
                7 => if_expr(a, b, boolean(false)),
                8 => or(and(eq(a, b.clone()), boolean(true)), b),
                _ => or(and(not(a), number(7.0)), b),
            }
        }
        let locals = [local("a"), local("b"), local("c")];
        for initial_seed in 0..256u64 {
            let input = expression(&mut (initial_seed + 1), 6, &locals);
            for allow_if_expressions in [false, true] {
                for assume_no_nan in [false, true] {
                    let facts = super::NonNanFacts { allow_if_expressions, ..Default::default() };
                    let mut expected = ret(input.clone());
                    expected.post_traverse_rvalues(&mut |value| -> Option<()> {
                        super::normalize_node(value, assume_no_nan, &facts);
                        None
                    });
                    let mut actual = ret(input.clone());
                    super::normalize_expression_roots(&mut actual, assume_no_nan, &facts);
                    assert_eq!(actual, expected, "seed {initial_seed}, if={allow_if_expressions}, nan={assume_no_nan}");
                }
            }
        }
    }

    #[test]
    fn reused_spines_match_flatten_fold_shape_origins_and_operand_storage() {
        use std::collections::BTreeSet;
        use crate::{node_origins, Traverse};

        fn expression(seed: &mut u64, nodes: usize, operation: BinaryOperation) -> RValue {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if nodes == 0 { return number((*seed >> 32) as f64); }
            let left_nodes = (*seed >> 32) as usize % nodes;
            let choice = (*seed >> 16) % 5;
            let left = expression(seed, left_nodes, operation);
            let right = expression(seed, nodes - left_nodes - 1, operation);
            let mut binary = Binary::new(left, right, if choice == 0 { BinaryOperation::Equal } else { operation });
            binary.node_origin = node_origins::Origin::synthesized("spine_test");
            let origin = binary.node_origin.0.as_mut().unwrap();
            origin.inlined = choice % 2 == 0;
            origin.cloned = choice % 3 == 0;
            origin.incomplete = choice == 4;
            binary.into()
        }
        fn boxes(value: &RValue, addresses: &mut BTreeSet<usize>) {
            value.visit_rvalues(&mut |child| {
                assert!(addresses.insert(child as *const RValue as usize));
                boxes(child, addresses);
                true
            });
        }
        fn origins(value: &RValue, records: &mut Vec<Option<(bool, bool, bool, Option<&'static str>)>>) {
            if let Some(origin) = node_origins::value(value) {
                records.push(origin.0.as_ref().map(|data| (data.inlined, data.cloned, data.incomplete, data.synthesized)));
            }
            value.visit_rvalues(&mut |child| { origins(child, records); true });
        }
        for operation in [BinaryOperation::And, BinaryOperation::Or] {
            for seed in 0..512 {
                let mut binary = Binary::new(
                    expression(&mut (seed + 1), 31, operation),
                    expression(&mut (seed + 513), 31, operation), operation);
                binary.node_origin = node_origins::Origin::synthesized("spine_root_test");
                let mut reference = binary.clone();
                binary = reference.clone();
                reference = reference.clone();
                let input = RValue::Binary(binary);
                let mut before = BTreeSet::new();
                boxes(&input, &mut before);
                let actual = super::reassociate_left(input.into_binary().unwrap(), operation);
                let expected = super::reassociate_left_reference(reference, operation);
                assert_eq!(actual, expected, "seed {seed}, operation {operation:?}");
                let mut after = BTreeSet::new();
                boxes(&actual, &mut after);
                assert_eq!(before, after, "every operand box must be reused");
                let mut actual_origins = Vec::new();
                let mut expected_origins = Vec::new();
                origins(&actual, &mut actual_origins);
                origins(&expected, &mut expected_origins);
                assert_eq!(actual_origins, expected_origins, "seed {seed}, origin policy");
            }
        }
    }

    #[test]
    fn long_logical_spines_keep_operand_order_in_both_directions() {
        std::thread::Builder::new().stack_size(16 * 1024 * 1024).spawn(|| {
            for operation in [BinaryOperation::And, BinaryOperation::Or] {
                for left_leaning in [false, true] {
                    let n = 4096;
                    let mut value = number(if left_leaning { 0.0 } else { (n - 1) as f64 });
                    if left_leaning {
                        for i in 1..n { value = Binary::new(value, number(i as f64), operation).into(); }
                    } else {
                        for i in (0..n - 1).rev() { value = Binary::new(number(i as f64), value, operation).into(); }
                    }
                    let pending = super::normalize_expression(&mut value, false, &Default::default());
                    super::finish_spine(&mut value, pending);
                    for i in (1..n).rev() {
                        let RValue::Binary(binary) = value else { panic!("missing spine node {i}"); };
                        assert_eq!(binary.operation, operation);
                        assert_eq!(*binary.right, number(i as f64));
                        value = *binary.left;
                    }
                    assert_eq!(value, number(0.0));
                }
            }
        }).unwrap().join().unwrap();
    }
}
