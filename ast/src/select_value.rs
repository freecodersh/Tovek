//! The value-exact `and`/`or` form of a two-way select.
//!
//! `if c then x = a else x = b end` (or its returns) reads as one expression
//! only when `and`/`or` can yield exactly `a` or `b`: the arm selected through
//! `and` must be truthy. SSA structuring folds register selects with this rule,
//! and the de-inliners fold a helper's `return` diamond with it, so a helper
//! and the copy Luau inlined into a caller reach the same shape.

use crate::{Binary, BinaryOperation, Literal, RValue, Reduce, Unary, UnaryOperation};

fn is_truthy(value: RValue) -> Option<bool> {
    match value.reduce_condition() {
        RValue::Unary(Unary {
            operation: UnaryOperation::Length,
            ..
        }) => Some(true),
        RValue::Literal(
            Literal::Boolean(true)
            | Literal::Number(_)
            | Literal::String(_)
            | Literal::Vector(..)
            | Literal::VectorD(..),
        )
        | RValue::Table(_)
        | RValue::Closure(_) => Some(true),
        RValue::Literal(Literal::Nil | Literal::Boolean(_)) => Some(false),
        RValue::Binary(Binary { operation: BinaryOperation::Or, left, right, .. }) => {
            match (is_truthy(*left), is_truthy(*right)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `value` is known truthy.
pub fn known_truthy(value: &RValue) -> bool {
    is_truthy(value.clone()) == Some(true)
}

/// `if condition then then_value else else_value` as an `and`/`or` value, or
/// `None` when no such form is exact. On success `condition` has been moved
/// out (left as `nil`); on failure it is untouched.
pub fn select_value(
    condition: &mut RValue,
    then_value: RValue,
    else_value: RValue,
) -> Option<RValue> {
    select(condition, then_value, else_value, &|_| false, false)
}

/// [`select_value`] of a comparison that loads a boolean for its arm.
pub fn select_operand(condition: &mut RValue, then_value: RValue, else_value: RValue) -> Option<RValue> {
    let boolean = |value: &RValue| match value {
        RValue::Literal(Literal::Boolean(value)) => Some(*value),
        _ => None,
    };
    let (given, negated) = match (boolean(&then_value), boolean(&else_value)) {
        (Some(given), None) => (given, !given),
        (None, Some(given)) => (given, given),
        _ => return select_value(condition, then_value, else_value),
    };
    let mut left = condition.clone();
    if negated { left = Unary::new(left, UnaryOperation::Not).reduce_condition(); }
    if !crate::is_boolean(&left) { return select_value(condition, then_value, else_value); }
    let other = if boolean(&then_value).is_some() { else_value } else { then_value };
    *condition = Literal::Nil.into();
    let operation = if given { BinaryOperation::Or } else { BinaryOperation::And };
    Some(Binary::new(left, other, operation).into())
}

/// [`select_value`], an `if` expression where only that compiles to a select:
/// the compiler tests the value before an `or`, but for a constant, and just
/// jumps past the other arm of an `if` expression.
pub fn select_value_or_expression(
    condition: &mut RValue,
    then_value: RValue,
    else_value: RValue,
) -> Option<RValue> {
    select(condition, then_value, else_value, &|_| false, true)
}

/// [`select_value`], taking the arms `assumed` holds as truthy: the
/// `and`/`or` form is then exact only where they are.
pub fn select_value_assuming(
    condition: &mut RValue,
    then_value: RValue,
    else_value: RValue,
    assumed: &dyn Fn(&RValue) -> bool,
) -> Option<RValue> {
    select(condition, then_value, else_value, assumed, false)
}

fn select(
    condition: &mut RValue,
    then_value: RValue,
    else_value: RValue,
    assumed: &dyn Fn(&RValue) -> bool,
    expressions: bool,
) -> Option<RValue> {
    let mut then_value = crate::untruncated(then_value);
    let mut else_value = crate::untruncated(else_value);
    if let RValue::Literal(Literal::Boolean(then_bool)) = then_value
        && let RValue::Literal(Literal::Boolean(else_bool)) = else_value
        && then_bool != else_bool
    {
        let cond = Unary::new(
            std::mem::replace(condition, Literal::Nil.into()),
            UnaryOperation::Not,
        );
        let cond = if then_bool {
            Unary::new(cond.into(), UnaryOperation::Not)
        } else {
            cond
        };
        return Some(cond.reduce());
    }
    if *condition == then_value && crate::is_total_pure(&then_value) {
        let condition = std::mem::replace(condition, Literal::Nil.into());
        return Some(Binary::new(condition, else_value, BinaryOperation::Or).reduce());
    }
    if *condition == else_value && crate::is_total_pure(&else_value) {
        let condition = std::mem::replace(condition, Literal::Nil.into());
        return Some(Binary::new(condition, then_value, BinaryOperation::And).reduce());
    }
    if let RValue::Unary(Unary {
        box value,
        operation: UnaryOperation::Not,
        ..
    }) = &*condition
    {
        if *value == else_value && crate::is_total_pure(&else_value) {
            *condition = Literal::Nil.into();
            return Some(Binary::new(else_value, then_value, BinaryOperation::Or).reduce());
        }
        if *value == then_value && crate::is_total_pure(&then_value) {
            *condition = Literal::Nil.into();
            return Some(Binary::new(then_value, else_value, BinaryOperation::And).reduce());
        }
    }
    let falls_back = |value: &RValue, fallback: &RValue| {
        !matches!(fallback, RValue::Literal(Literal::Boolean(_)))
            && matches!(value, RValue::Binary(Binary { operation: BinaryOperation::Or, right, .. }) if **right == *fallback)
    };
    let or_tail = if falls_back(&then_value, &else_value) {
        Some((std::mem::replace(condition, Literal::Nil.into()), then_value.clone()))
    } else if falls_back(&else_value, &then_value) {
        Some((Unary::new(std::mem::replace(condition, Literal::Nil.into()), UnaryOperation::Not).into(), else_value.clone()))
    } else {
        None
    };
    if let Some((condition, RValue::Binary(Binary { left, right, .. }))) = or_tail {
        let chosen = Binary::new(condition.reduce_condition(), *left, BinaryOperation::And);
        return Some(Binary::new(chosen.into(), *right, BinaryOperation::Or).reduce());
    }
    let then_truthy = match is_truthy(then_value.clone()) {
        Some(truthy) => truthy,
        None if assumed(&then_value) => true,
        None if crate::is_total_pure(&then_value) => {
            let value = match &*condition {
                RValue::Binary(binary) if binary.operation == BinaryOperation::And => {
                    binary.right.as_ref()
                }
                value => value,
            };
            crate::is_total_pure(value) && *value == then_value
        }
        None => false,
    };
    let tested = |value: &RValue| matches!(value, RValue::Table(_) | RValue::Closure(_));
    if expressions && (tested(&then_value) || !then_truthy && tested(&else_value)) {
        let condition = std::mem::replace(condition, Literal::Nil.into()).reduce_condition();
        if matches!(then_value, RValue::Literal(Literal::Nil)) {
            let condition = Unary::new(condition, UnaryOperation::Not).reduce_condition();
            return Some(crate::IfExpression::new(condition, else_value, then_value).into());
        }
        return Some(crate::IfExpression::new(condition, then_value, else_value).into());
    }
    let else_truthy = is_truthy(else_value.clone()).unwrap_or_else(|| assumed(&else_value));
    let cond = if !then_truthy && !else_truthy {
        return None;
    } else if !then_truthy {
        std::mem::swap(&mut then_value, &mut else_value);
        Unary::new(
            std::mem::replace(condition, Literal::Nil.into()),
            UnaryOperation::Not,
        )
        .reduce_condition()
    } else if !else_truthy {
        std::mem::replace(condition, Literal::Nil.into()).reduce_condition()
    } else {
        let cond = std::mem::replace(condition, Literal::Nil.into()).reduce_condition();
        match cond {
            RValue::Unary(Unary {
                box value,
                operation: UnaryOperation::Not,
                ..
            }) => {
                std::mem::swap(&mut then_value, &mut else_value);
                value
            }
            RValue::Binary(mut binary) if binary.operation == BinaryOperation::NotEqual => {
                std::mem::swap(&mut then_value, &mut else_value);
                binary.operation = BinaryOperation::Equal;
                binary.into()
            }
            cond => cond,
        }
    };

    Some(
        Binary::new(
            Binary::new(cond, then_value, BinaryOperation::And).into(),
            else_value,
            BinaryOperation::Or,
        )
        .reduce(),
    )
}

#[cfg(test)]
mod tests {
    use super::select_value;
    use crate::{Binary, BinaryOperation, Global, Literal, RValue, Unary, UnaryOperation};

    fn global(name: &str) -> RValue {
        RValue::Global(Global::from(name))
    }

    fn string(value: &str) -> RValue {
        RValue::Literal(Literal::String(value.as_bytes().to_vec()))
    }

    #[test]
    fn a_table_chosen_without_a_test_is_an_if_expression() {
        let select = |then_value: RValue, else_value: RValue| {
            super::select_value_or_expression(&mut global("c"), then_value, else_value).unwrap().to_string()
        };
        let table = || RValue::Table(crate::Table::default());
        assert_eq!(select(global("x"), table()), "if c then x else {}");
        assert_eq!(select(table(), RValue::Literal(Literal::Nil)), "if c then {} else nil");
        assert_eq!(select(string("x"), global("y")), "c and \"x\" or y");
        assert_eq!(select_value(&mut global("c"), table(), global("y")).unwrap().to_string(), "c and {} or y");
    }

    #[test]
    fn an_or_with_the_other_arm_is_the_whole_select() {
        let or = |left, right| -> RValue { Binary::new(left, right, BinaryOperation::Or).into() };
        let select = |then_value, else_value| select_value(&mut global("c"), then_value, else_value).unwrap().to_string();
        assert_eq!(select(or(global("b"), global("k")), global("k")), "c and b or k");
        assert_eq!(select(global("k"), or(global("b"), global("k"))), "not c and b or k");
    }

    #[test]
    fn truthy_arms_take_the_positive_polarity() {
        let equal = || Binary::new(global("a"), global("b"), BinaryOperation::Equal).into();
        let mut not_equal: RValue = Binary::new(global("a"), global("b"), BinaryOperation::NotEqual).into();
        let flipped = select_value(&mut not_equal, string("x"), string("y")).unwrap();
        let mut equal: RValue = equal();
        let straight = select_value(&mut equal, string("y"), string("x")).unwrap();
        assert_eq!(flipped.to_string(), straight.to_string());
        assert_eq!(straight.to_string(), "a == b and \"y\" or \"x\"");
    }

    #[test]
    fn an_or_ending_in_a_truthy_value_is_truthy_and_folds_into_the_select() {
        let call = || RValue::Call(crate::Call::new(global("f"), vec![global("s")]));
        let zero = || RValue::Literal(Literal::Number(0.0));
        let mut condition: RValue = Unary::new(global("s"), UnaryOperation::Not).into();
        let select = select_value(&mut condition, zero(), Binary::new(call(), zero(), BinaryOperation::Or).into()).unwrap();
        assert_eq!(select.to_string(), "s and f(s) or 0");
    }

    #[test]
    fn negated_condition_selects_read_as_and_or() {
        let x = crate::RcLocal::new(crate::Local::new(Some("x".into())));
        let read = || RValue::Local(x.clone());
        let mut condition: RValue = Unary::new(read(), UnaryOperation::Not).into();
        assert_eq!(select_value(&mut condition, Literal::Nil.into(), read()).unwrap().to_string(), "x or nil");
        let mut condition: RValue = Unary::new(read(), UnaryOperation::Not).into();
        assert_eq!(select_value(&mut condition, read(), string("b")).unwrap().to_string(), "x and \"b\"");
        let mut condition: RValue = Unary::new(global("g"), UnaryOperation::Not).into();
        assert!(select_value(&mut condition, Literal::Nil.into(), global("g")).is_none());
    }
}
