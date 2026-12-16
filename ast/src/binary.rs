use std::fmt;

use crate::{Literal, LocalRw, RValue, RcLocal, Reduce, SideEffects, Traverse};

use super::{Unary, UnaryOperation};

#[derive(Debug, PartialEq, Eq, PartialOrd, Copy, Clone)]
pub enum BinaryOperation {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Concat,
    Equal,
    NotEqual,
    LessThanOrEqual,
    GreaterThanOrEqual,
    LessThan,
    GreaterThan,
    And,
    Or,
    IDiv,
}

impl BinaryOperation {
    pub fn is_comparator(&self) -> bool {
        matches!(
            self,
            BinaryOperation::Equal
                | BinaryOperation::NotEqual
                | BinaryOperation::LessThanOrEqual
                | BinaryOperation::GreaterThanOrEqual
                | BinaryOperation::LessThan
                | BinaryOperation::GreaterThan
        )
    }
}

/// True when `r` is statically known to evaluate to a `boolean` value, so that
/// wrapping/unwrapping it in `and`/`or`/`not` cannot change which concrete value
/// it produces (only its truthiness, which is already pinned by being boolean).
///
/// Conservative by design: an `_ => false` under-approximation is always safe —
/// callers only use a `true` result to *skip* a coercion that would be a no-op,
/// never to perform a rewrite that depends on a `false` answer.
///
/// `not X` is always boolean regardless of `X`. Method names alone are not type
/// proofs: an arbitrary table can expose an `IsA` method returning any value.
/// Whether `r` always yields a boolean.
pub fn is_boolean(r: &RValue) -> bool {
    match r {
        RValue::Binary(binary) if binary.operation.is_comparator() => true,
        RValue::Binary(Binary {
            left,
            right,
            operation: BinaryOperation::And | BinaryOperation::Or,
            ..
        }) => is_boolean(left) && is_boolean(right),
        RValue::Unary(unary) if unary.operation == crate::UnaryOperation::Not => true,
        RValue::Literal(Literal::Boolean(_)) => true,
        _ => false,
    }
}

impl fmt::Display for BinaryOperation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{}",
            match self {
                BinaryOperation::Add => "+",
                BinaryOperation::Sub => "-",
                BinaryOperation::Mul => "*",
                BinaryOperation::Div => "/",
                BinaryOperation::Mod => "%",
                BinaryOperation::Pow => "^",
                BinaryOperation::Concat => "..",
                BinaryOperation::Equal => "==",
                BinaryOperation::NotEqual => "~=",
                BinaryOperation::LessThanOrEqual => "<=",
                BinaryOperation::GreaterThanOrEqual => ">=",
                BinaryOperation::LessThan => "<",
                BinaryOperation::GreaterThan => ">",
                BinaryOperation::And => "and",
                BinaryOperation::Or => "or",
                BinaryOperation::IDiv => "//",
            }
        )
    }
}

#[derive(Clone, PartialEq)]
pub struct Binary {
    pub node_origin: crate::node_origins::Origin,
    pub left: Box<RValue>,
    pub right: Box<RValue>,
    pub operation: BinaryOperation,
}

impl Traverse for Binary {
    fn visit_rvalues<'a, F: FnMut(&'a crate::RValue) -> bool + ?Sized>(&'a self, visit: &mut F) -> bool {
        visit(&self.left) && visit(&self.right)
    }

    fn visit_rvalues_mut<'a, F: FnMut(&'a mut crate::RValue) -> bool + ?Sized>(&'a mut self, visit: &mut F) -> bool {
        visit(&mut self.left) && visit(&mut self.right)
    }

    fn rvalues_mut(&mut self) -> Vec<&mut RValue> {
        vec![&mut self.left, &mut self.right]
    }

    fn rvalues(&self) -> Vec<&RValue> {
        vec![&self.left, &self.right]
    }
}

impl SideEffects for Binary {
    fn has_side_effects(&self) -> bool {
        self.left.has_side_effects() || self.right.has_side_effects()
    }
}

fn repeats_last_operand(left: &RValue, right: &RValue, operation: BinaryOperation) -> bool {
    matches!(operation, BinaryOperation::And | BinaryOperation::Or)
        && matches!(left, RValue::Binary(inner) if inner.operation == operation && *inner.right == *right)
        && crate::is_total_pure(right)
}

fn repeats_first_operand(left: &RValue, right: &RValue, operation: BinaryOperation) -> bool {
    matches!(operation, BinaryOperation::And | BinaryOperation::Or)
        && matches!(right, RValue::Binary(inner) if inner.operation == operation && *inner.left == *left)
        && crate::is_total_pure(left)
}

impl<'a: 'b, 'b> Reduce for Binary {
    fn reduce(self) -> RValue {
        let mut left_box = self.left;
        let mut right_box = self.right;
        let left = std::mem::replace(left_box.as_mut(), Literal::Nil.into()).reduce();
        let right = std::mem::replace(right_box.as_mut(), Literal::Nil.into()).reduce();
        match (left, right, self.operation) {
            (
                RValue::Unary(Unary {
                    operation: UnaryOperation::Not,
                    value: left,
                    node_origin: left_origin,
                }),
                RValue::Unary(Unary {
                    operation: UnaryOperation::Not,
                    value: right,
                    node_origin: right_origin,
                }),
                BinaryOperation::And | BinaryOperation::Or,
            ) if !(left_origin.1.known() && right_origin.1.known()) => Unary {
                node_origin: Default::default(),
                value: Box::new(
                    Binary {
                        node_origin: Default::default(),
                        left,
                        right,
                        operation: if self.operation == BinaryOperation::And {
                            BinaryOperation::Or
                        } else {
                            BinaryOperation::And
                        },
                    }
                    .into(),
                ),
                operation: UnaryOperation::Not,
            }
            .into(),
            (
                RValue::Literal(Literal::Boolean(left)),
                RValue::Literal(Literal::Boolean(right)),
                BinaryOperation::And | BinaryOperation::Or,
            ) => Literal::Boolean(if self.operation == BinaryOperation::And {
                left && right
            } else {
                left || right
            })
            .into(),
            (
                RValue::Literal(Literal::Boolean(left)),
                right,
                BinaryOperation::And | BinaryOperation::Or,
            ) => match self.operation {
                BinaryOperation::And if !left => RValue::Literal(Literal::Boolean(false)),
                BinaryOperation::And => right.reduce(),
                BinaryOperation::Or if left => RValue::Literal(Literal::Boolean(true)),
                BinaryOperation::Or => right.reduce(),
                _ => unreachable!(),
            },
            (left, right, BinaryOperation::And | BinaryOperation::Or)
                if !matches!(&left, RValue::Local(_))
                    && crate::is_total_pure(&left) && crate::is_total_pure(&right) && left == right =>
            {
                left
            }
            (
                RValue::Binary(Binary {
                    left:
                        box value @ RValue::Unary(Unary {
                            operation: UnaryOperation::Not,
                            ..
                        }),
                    right: box RValue::Literal(Literal::Boolean(true)),
                    operation: BinaryOperation::And,
                    ..
                }),
                RValue::Literal(Literal::Boolean(false)),
                BinaryOperation::Or,
            ) => value,
            (left, right, operation) if repeats_last_operand(&left, &right, operation) => left,
            (left, right, operation) if repeats_first_operand(&left, &right, operation) => right,
            (left, right, operation) => {
                *left_box = left;
                *right_box = right;
                Self { node_origin: Default::default(), left: left_box, right: right_box, operation }.into()
            }
        }
    }

    fn reduce_condition(self) -> RValue {
        let mut left_box = self.left;
        let mut right_box = self.right;
        let conditions = matches!(self.operation, BinaryOperation::And | BinaryOperation::Or);
        let left = std::mem::replace(left_box.as_mut(), Literal::Nil.into());
        let left = if conditions { left.reduce_condition() } else { left.reduce() };
        let right = std::mem::replace(right_box.as_mut(), Literal::Nil.into());
        let right = if conditions { right.reduce_condition() } else { right.reduce() };
        match (left, right, self.operation) {
            (
                RValue::Unary(Unary {
                    operation: UnaryOperation::Not,
                    value: left,
                    ..
                }),
                RValue::Unary(Unary {
                    operation: UnaryOperation::Not,
                    value: right,
                    ..
                }),
                BinaryOperation::And | BinaryOperation::Or,
            ) => Unary {
                node_origin: Default::default(),
                value: Box::new(
                    Binary {
                        node_origin: Default::default(),
                        left,
                        right,
                        operation: if self.operation == BinaryOperation::And {
                            BinaryOperation::Or
                        } else {
                            BinaryOperation::And
                        },
                    }
                    .into(),
                ),
                operation: UnaryOperation::Not,
            }
            .into(),
            (
                RValue::Literal(Literal::Boolean(left)),
                RValue::Literal(Literal::Boolean(right)),
                BinaryOperation::And | BinaryOperation::Or,
            ) => Literal::Boolean(if self.operation == BinaryOperation::And {
                left && right
            } else {
                left || right
            })
            .into(),
            (
                RValue::Literal(Literal::Boolean(left)),
                right,
                BinaryOperation::And | BinaryOperation::Or,
            ) => match self.operation {
                BinaryOperation::And if !left => RValue::Literal(Literal::Boolean(false)),
                BinaryOperation::And => right.reduce(),
                BinaryOperation::Or if left => RValue::Literal(Literal::Boolean(true)),
                BinaryOperation::Or => right.reduce(),
                _ => unreachable!(),
            },
            (
                left,
                RValue::Literal(Literal::Boolean(right)),
                BinaryOperation::And | BinaryOperation::Or,
            ) => match self.operation {
                BinaryOperation::And if right => left.reduce(),
                BinaryOperation::Or if !right => left.reduce(),
                _ if crate::is_total_pure(&left) => RValue::Literal(Literal::Boolean(right)),
                operation => {
                    *left_box = left;
                    *right_box = RValue::Literal(Literal::Boolean(right));
                    Self { node_origin: Default::default(), left: left_box, right: right_box, operation }.into()
                }
            },
            (left, right, operation) if repeats_last_operand(&left, &right, operation) => left,
            (left, right, operation) if repeats_first_operand(&left, &right, operation) => right,
            (left, right, operation) => {
                *left_box = left;
                *right_box = right;
                Self { node_origin: Default::default(), left: left_box, right: right_box, operation }.into()
            }
        }
    }
}

impl Binary {
    pub fn new(left: RValue, right: RValue, operation: BinaryOperation) -> Self {
        Self {
            node_origin: Default::default(),
            left: Box::new(left),
            right: Box::new(right),
            operation,
        }
    }

    pub fn precedence(&self) -> usize {
        match self.operation {
            BinaryOperation::Pow => 8,
            BinaryOperation::Mul
            | BinaryOperation::Div
            | BinaryOperation::Mod
            | BinaryOperation::IDiv => 6,
            BinaryOperation::Add | BinaryOperation::Sub => 5,
            BinaryOperation::Concat => 4,
            BinaryOperation::LessThan
            | BinaryOperation::GreaterThan
            | BinaryOperation::LessThanOrEqual
            | BinaryOperation::GreaterThanOrEqual
            | BinaryOperation::Equal
            | BinaryOperation::NotEqual => 3,
            BinaryOperation::And => 2,
            BinaryOperation::Or => 1,
        }
    }

    pub fn right_associative(&self) -> bool {
        matches!(
            self.operation,
            BinaryOperation::Pow | BinaryOperation::Concat
        )
    }

    /// Whether the left operand prints parenthesized. A comparison inside a
    /// comparison is, though left association needs none: `(a == b) == c`
    /// says what `a == b == c` leaves the reader to work out.
    pub fn left_group(&self) -> bool {
        self.precedence() > self.left.precedence()
            || (self.precedence() == self.left.precedence() && self.right_associative())
            || (self.operation.is_comparator()
                && (matches!(self.left.as_ref(), RValue::Binary(left) if left.operation.is_comparator())
                    || matches!(self.left.as_ref(), RValue::Unary(left) if left.operation == UnaryOperation::Not)))
    }

    pub fn right_group(&self) -> bool {
        self.precedence() > self.right.precedence()
            || (self.precedence() == self.right.precedence() && !self.right_associative())
    }
}

impl LocalRw for Binary {
    fn visit_local_reads<'a, F: FnMut(&'a RcLocal) -> bool + ?Sized>(&'a self, visit: &mut F) -> bool {
        self.left.visit_local_reads(visit) && self.right.visit_local_reads(visit)
    }

    fn values_read(&self) -> Vec<&RcLocal> {
        crate::local::collect_reads(self)
    }

    fn visit_local_reads_mut<'a, F: FnMut(&'a mut RcLocal) -> bool + ?Sized>(&'a mut self, visit: &mut F) -> bool {
        self.left.visit_local_reads_mut(visit) && self.right.visit_local_reads_mut(visit)
    }

    fn values_read_mut(&mut self) -> Vec<&mut RcLocal> {
        crate::local::collect_reads_mut(self)
    }
}

impl fmt::Display for Binary {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let parentheses = |group: bool, rvalue: &RValue| {
            if group {
                format!("({})", rvalue)
            } else {
                format!("{}", rvalue)
            }
        };

        write!(
            f,
            "{} {} {}",
            parentheses(self.left_group(), self.left.as_ref()),
            self.operation,
            parentheses(self.right_group(), self.right.as_ref()),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::{Binary, BinaryOperation, Global, Index, Literal, RValue, RcLocal, Reduce};

    fn local() -> RValue {
        RValue::Local(RcLocal::default())
    }
    fn global(name: &str) -> RValue {
        RValue::Global(Global::from(name))
    }
    fn boolean(b: bool) -> RValue {
        RValue::Literal(Literal::Boolean(b))
    }
    fn is_binary(r: &RValue, op: BinaryOperation) -> bool {
        matches!(r, RValue::Binary(b) if b.operation == op)
    }

    #[test]
    fn comparison_groups_a_negated_left_operand() {
        let negated: RValue = crate::Unary::new(global("active"), crate::UnaryOperation::Not).into();
        let condition = Binary::new(negated, Literal::Boolean(false).into(), BinaryOperation::Equal);
        assert!(condition.left_group());
        assert_eq!(RValue::from(condition).to_string(), "(not active) == false");
    }

    #[test]
    fn idempotence_folds_only_pure_nonlocal_operands() {
        let value: RValue = crate::Unary::new(local(), crate::UnaryOperation::Not).into();
        for operation in [BinaryOperation::And, BinaryOperation::Or] {
            let literal = RValue::Literal(Literal::String(b"value".to_vec()));
            assert_eq!(Binary::new(literal.clone(), literal.clone(), operation).reduce(), literal);
            let kept = Binary::new(global("foo"), global("foo"), operation).reduce();
            assert!(is_binary(&kept, operation));
        }
        assert!(matches!(Binary::new(value.clone(), value, BinaryOperation::Or).reduce(), RValue::Unary(_)));
    }

    #[test]
    fn repeated_local_logical_operands_keep_eager_reads() {
        let value = local();
        for operation in [BinaryOperation::And, BinaryOperation::Or] {
            let snapshot: RValue = Binary::new(value.clone(), value.clone(), operation).into();
            let expression = Binary::new(
                snapshot.clone(),
                crate::Call::new(global("change"), Vec::new()).into(),
                BinaryOperation::Add,
            );
            let reduced = expression.clone().reduce();
            assert_eq!(reduced, expression.into());
            assert_eq!(snapshot.clone().reduce_condition(), snapshot);
        }
    }

    #[test]
    fn signed_zero_operands_are_not_the_same_value() {
        let number = |value: f64| RValue::Literal(Literal::Number(value));
        for operation in [BinaryOperation::And, BinaryOperation::Or] {
            let reduced = Binary::new(number(-0.0), number(0.0), operation).reduce();
            assert!(is_binary(&reduced, operation), "{operation:?}");
        }
        let nan = number(f64::NAN);
        assert_eq!(Binary::new(nan.clone(), nan.clone(), BinaryOperation::And).reduce(), nan);
    }

    #[test]
    fn a_repeated_last_operand_folds_only_when_pure() {
        let (p, x) = (RcLocal::default(), RcLocal::default());
        let and = |l: RValue, r: RValue| -> RValue { Binary::new(l, r, BinaryOperation::And).into() };
        let doubled = Binary::new(and(RValue::Local(p.clone()), RValue::Local(x.clone())), RValue::Local(x.clone()), BinaryOperation::And);
        assert_eq!(doubled.clone().reduce(), and(RValue::Local(p.clone()), RValue::Local(x.clone())));
        assert_eq!(doubled.reduce_condition(), and(RValue::Local(p.clone()), RValue::Local(x.clone())));
        let read = Binary::new(and(RValue::Local(p.clone()), global("x")), global("x"), BinaryOperation::And).reduce();
        assert!(matches!(&read, RValue::Binary(outer) if is_binary(&outer.left, BinaryOperation::And)));
    }

    #[test]
    fn and_false_or_true_fold_only_pure_left() {
        assert_eq!(
            Binary::new(local(), boolean(false), BinaryOperation::And).reduce_condition(),
            boolean(false)
        );
        assert_eq!(
            Binary::new(local(), boolean(true), BinaryOperation::Or).reduce_condition(),
            boolean(true)
        );

        let and_kept =
            Binary::new(global("foo"), boolean(false), BinaryOperation::And).reduce_condition();
        assert!(is_binary(&and_kept, BinaryOperation::And));
        let or_kept =
            Binary::new(global("foo"), boolean(true), BinaryOperation::Or).reduce_condition();
        assert!(is_binary(&or_kept, BinaryOperation::Or));

        let raising_index = RValue::Index(Index::new(
            RValue::Literal(Literal::Nil),
            RValue::Literal(Literal::String(b"field".to_vec())),
        ));
        let raising_kept =
            Binary::new(raising_index, boolean(false), BinaryOperation::And).reduce_condition();
        assert!(is_binary(&raising_kept, BinaryOperation::And));
    }

    #[test]
    fn and_true_or_false_keep_left() {
        let x = RcLocal::default();
        assert_eq!(
            Binary::new(
                RValue::Local(x.clone()),
                boolean(true),
                BinaryOperation::And
            )
            .reduce_condition(),
            RValue::Local(x.clone())
        );
        let kept =
            Binary::new(global("foo"), boolean(false), BinaryOperation::Or).reduce_condition();
        assert_eq!(kept, global("foo"));
    }
}

crate::node_origins::semantic_debug!(Binary; left,right,operation);
