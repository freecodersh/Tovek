use std::fmt;

use crate::{Literal, LocalRw, RValue, RcLocal, Reduce, SideEffects, Traverse};

use super::{Binary, BinaryOperation};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum UnaryOperation {
    Not,
    Negate,
    Length,
}

impl fmt::Display for UnaryOperation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Not => write!(f, "not "),
            Self::Negate => write!(f, "-"),
            Self::Length => write!(f, "#"),
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct Unary {
    pub node_origin: crate::node_origins::Origin,
    pub value: Box<RValue>,
    pub operation: UnaryOperation,
}

impl SideEffects for Unary {
    fn has_side_effects(&self) -> bool {
        matches!(
            self.operation,
            UnaryOperation::Negate | UnaryOperation::Length
        ) || self.value.has_side_effects()
    }
}

impl Traverse for Unary {
    fn visit_rvalues<'a, F: FnMut(&'a crate::RValue) -> bool + ?Sized>(&'a self, visit: &mut F) -> bool {
        visit(&self.value)
    }

    fn visit_rvalues_mut<'a, F: FnMut(&'a mut crate::RValue) -> bool + ?Sized>(&'a mut self, visit: &mut F) -> bool {
        visit(&mut self.value)
    }

    fn rvalues_mut(&mut self) -> Vec<&mut RValue> {
        vec![&mut self.value]
    }

    fn rvalues(&self) -> Vec<&RValue> {
        vec![&self.value]
    }
}

fn negated_operands(value: RValue) -> Result<Binary, RValue> {
    let RValue::Binary(Binary { node_origin, left, right, operation: operation @ (BinaryOperation::And | BinaryOperation::Or) }) = value else {
        return Err(value);
    };
    let negated = |operand: Box<RValue>| {
        let before = operand.clone();
        match (Unary { node_origin: Default::default(), value: operand, operation: UnaryOperation::Not }).reduce_condition() {
            RValue::Unary(Unary { value, operation: UnaryOperation::Not, .. }) if value == before => Err(value),
            reduced => Ok(Box::new(reduced)),
        }
    };
    let not = |operand: Box<RValue>| -> Box<RValue> {
        Box::new(Unary { node_origin: Default::default(), value: operand, operation: UnaryOperation::Not }.into())
    };
    match (negated(left), negated(right)) {
        (Err(left), Err(right)) => Err(Binary { node_origin, left, right, operation }.into()),
        (left, right) => Ok(Binary {
            node_origin: Default::default(),
            left: left.unwrap_or_else(not),
            right: right.unwrap_or_else(not),
            operation: if operation == BinaryOperation::And { BinaryOperation::Or } else { BinaryOperation::And },
        }),
    }
}

impl Reduce for Unary {
    fn reduce(self) -> RValue {
        use crate::binary::is_boolean;

        let ensure_boolean = |r| {
            if is_boolean(&r) {
                r
            } else {
                Binary::new(
                    Binary::new(r, Literal::Boolean(true).into(), BinaryOperation::And).into(),
                    Literal::Boolean(false).into(),
                    BinaryOperation::Or,
                )
                .into()
            }
        };

        let mut value_box = self.value;
        let mut value = std::mem::replace(value_box.as_mut(), Literal::Nil.into()).reduce();
        if self.operation == UnaryOperation::Not {
            value = match negated_operands(value) {
                Ok(negated) => return ensure_boolean(negated.reduce_condition()),
                Err(value) => value,
            };
        }
        match (value, self.operation) {
            (RValue::Literal(Literal::Boolean(value)), UnaryOperation::Not) => {
                RValue::Literal(Literal::Boolean(!value))
            }
            (
                RValue::Unary(Unary {
                    box value,
                    operation: UnaryOperation::Not,
                    ..
                }),
                UnaryOperation::Not,
            ) => ensure_boolean(value.reduce_condition()),
            (RValue::Literal(Literal::Number(value)), UnaryOperation::Negate) => {
                RValue::Literal(Literal::Number(-value))
            }
            (RValue::Literal(Literal::String(value)), UnaryOperation::Length) => {
                RValue::Literal(Literal::Number(value.len() as f64))
            }
            (
                RValue::Binary(Binary {
                    left,
                    right,
                    operation: BinaryOperation::Equal,
                    ..
                }),
                UnaryOperation::Not,
            ) => Binary {
                node_origin: Default::default(),
                left,
                right,
                operation: BinaryOperation::NotEqual,
            }
            .reduce(),
            (
                RValue::Binary(Binary {
                    left,
                    right,
                    operation: BinaryOperation::NotEqual,
                    ..
                }),
                UnaryOperation::Not,
            ) => Binary {
                node_origin: Default::default(),
                left,
                right,
                operation: BinaryOperation::Equal,
            }
            .reduce(),
            (value, operation) => {
                *value_box = value;
                Self { node_origin: Default::default(), value: value_box, operation }.into()
            }
        }
    }

    fn reduce_condition(self) -> RValue {
        if self.operation == UnaryOperation::Negate {
            return self.reduce();
        }
        if self.operation == UnaryOperation::Length {
            let mut value_box = self.value;
            let value = std::mem::replace(value_box.as_mut(), Literal::Nil.into()).reduce();
            return if crate::is_total_pure(&value)
                && matches!(
                    value,
                    RValue::Literal(Literal::String(_)) | RValue::Table(_)
                ) {
                RValue::Literal(Literal::Boolean(true))
            } else {
                *value_box = value;
                Unary {
                    node_origin: Default::default(),
                    value: value_box,
                    operation: UnaryOperation::Length,
                }.into()
            };
        }

        let mut value_box = self.value;
        let mut value = std::mem::replace(value_box.as_mut(), Literal::Nil.into()).reduce_condition();
        if self.operation == UnaryOperation::Not {
            value = match negated_operands(value) {
                Ok(negated) => return negated.reduce_condition(),
                Err(value) => value,
            };
        }
        match (value, self.operation) {
            (RValue::Literal(Literal::Boolean(value)), UnaryOperation::Not) => {
                RValue::Literal(Literal::Boolean(!value))
            }
            (
                RValue::Unary(Unary {
                    box value,
                    operation: UnaryOperation::Not,
                    ..
                }),
                UnaryOperation::Not,
            ) => value.reduce_condition(),
            (RValue::Literal(Literal::Number(value)), UnaryOperation::Negate) => {
                RValue::Literal(Literal::Number(-value))
            }
            (
                RValue::Binary(Binary {
                    left,
                    right,
                    operation: BinaryOperation::Equal,
                    ..
                }),
                UnaryOperation::Not,
            ) => Binary {
                node_origin: Default::default(),
                left,
                right,
                operation: BinaryOperation::NotEqual,
            }
            .reduce_condition(),
            (
                RValue::Binary(Binary {
                    left,
                    right,
                    operation: BinaryOperation::NotEqual,
                    ..
                }),
                UnaryOperation::Not,
            ) => Binary {
                node_origin: Default::default(),
                left,
                right,
                operation: BinaryOperation::Equal,
            }
            .reduce_condition(),
            (value, operation) => {
                *value_box = value;
                Self { node_origin: Default::default(), value: value_box, operation }.into()
            }
        }
    }
}

impl Unary {
    pub fn new(value: RValue, operation: UnaryOperation) -> Self {
        Self {
            node_origin: Default::default(),
            value: Box::new(value),
            operation,
        }
    }

    pub fn precedence(&self) -> usize {
        7
    }

    pub fn group(&self) -> bool {
        (self.precedence() > self.value.precedence())
            || (matches!(self.operation, UnaryOperation::Negate)
                && (matches!(
                    *self.value,
                    RValue::Unary(Unary {
                        operation: UnaryOperation::Negate,
                        ..
                    })
                ) || matches!(&*self.value, RValue::Literal(literal) if literal.prints_negated())))
    }
}

impl LocalRw for Unary {
    fn visit_local_reads<'a, F: FnMut(&'a RcLocal) -> bool + ?Sized>(&'a self, visit: &mut F) -> bool {
        self.value.visit_local_reads(visit)
    }

    fn values_read(&self) -> Vec<&RcLocal> {
        crate::local::collect_reads(self)
    }

    fn visit_local_reads_mut<'a, F: FnMut(&'a mut RcLocal) -> bool + ?Sized>(&'a mut self, visit: &mut F) -> bool {
        self.value.visit_local_reads_mut(visit)
    }

    fn values_read_mut(&mut self) -> Vec<&mut RcLocal> {
        crate::local::collect_reads_mut(self)
    }
}

impl fmt::Display for Unary {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{}{}",
            self.operation,
            if self.group() {
                format!("({})", self.value)
            } else {
                format!("{}", self.value)
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::{Global, Literal, RValue, RcLocal, Reduce, Table, Unary, UnaryOperation};

    fn len_condition(value: RValue) -> RValue {
        Unary::new(value, UnaryOperation::Length).reduce_condition()
    }
    fn is_length(r: &RValue) -> bool {
        matches!(r, RValue::Unary(u) if u.operation == UnaryOperation::Length)
    }

    #[test]
    fn length_of_local_or_side_effect_stays_a_length() {
        assert!(is_length(&len_condition(RValue::Local(RcLocal::default()))));
        assert!(is_length(&len_condition(RValue::Global(Global::from(
            "foo"
        )))));
    }

    #[test]
    fn length_of_string_or_table_literal_folds_true() {
        assert_eq!(
            len_condition(RValue::Literal(Literal::String(b"abc".to_vec()))),
            RValue::Literal(Literal::Boolean(true))
        );
        assert_eq!(
            len_condition(RValue::Table(Table::default())),
            RValue::Literal(Literal::Boolean(true))
        );
    }

    #[test]
    fn length_of_table_with_dynamic_key_keeps_possible_error() {
        let key = RValue::Local(RcLocal::default());
        let table = RValue::Table(Table::new(vec![(
            Some(key),
            RValue::Literal(Literal::Number(1.0)),
        )]));
        assert!(is_length(&len_condition(table)));
    }
}

crate::node_origins::semantic_debug!(Unary; value,operation);
