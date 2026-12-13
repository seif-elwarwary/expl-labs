use crate::parser::{BinaryOp, Expr, Literal};
use crate::plan::LogicalPlan;
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy)]
pub struct OptimizerConfig {
    pub constant_folding: bool,
    pub projection_pushdown: bool,
    pub predicate_pushdown: bool,
}

impl OptimizerConfig {
    pub fn all_on() -> Self {
        Self {
            constant_folding: true,
            projection_pushdown: true,
            predicate_pushdown: true,
        }
    }

    pub fn all_off() -> Self {
        Self {
            constant_folding: false,
            projection_pushdown: false,
            predicate_pushdown: false,
        }
    }
}

pub fn optimize(plan: LogicalPlan, cfg: OptimizerConfig) -> LogicalPlan {
    let mut p = plan;
    if cfg.constant_folding {
        p = fold_constants_plan(p);
    }
    if cfg.predicate_pushdown {
        p = push_predicates(p, Vec::new());
    }
    if cfg.projection_pushdown {
        let mut required = BTreeSet::new();
        let mut needs_all = false;
        collect_required_cols(&p, &mut required, &mut needs_all);
        if !needs_all && !required.is_empty() {
            p = apply_projection_pushdown(p, required.into_iter().collect());
        }
    }
    p
}

/// Rule 1: Constant Folding (e.g. `18 + 2 -> 20`, `true AND x -> x`).
pub fn fold_expr(expr: Expr) -> Expr {
    match expr {
        Expr::BinaryOp { left, op, right } => {
            let l = fold_expr(*left);
            let r = fold_expr(*right);
            match (&l, op, &r) {
                (Expr::Literal(Literal::Int(a)), BinaryOp::Add, Expr::Literal(Literal::Int(b))) => {
                    Expr::Literal(Literal::Int(a.saturating_add(*b)))
                }
                (Expr::Literal(Literal::Int(a)), BinaryOp::Sub, Expr::Literal(Literal::Int(b))) => {
                    Expr::Literal(Literal::Int(a.saturating_sub(*b)))
                }
                (Expr::Literal(Literal::Int(a)), BinaryOp::Mul, Expr::Literal(Literal::Int(b))) => {
                    Expr::Literal(Literal::Int(a.saturating_mul(*b)))
                }
                (Expr::Literal(Literal::Int(a)), BinaryOp::Div, Expr::Literal(Literal::Int(b)))
                    if *b != 0 =>
                {
                    Expr::Literal(Literal::Int(a / b))
                }
                (
                    Expr::Literal(Literal::Float(a)),
                    BinaryOp::Add,
                    Expr::Literal(Literal::Float(b)),
                ) => Expr::Literal(Literal::Float(a + b)),
                (
                    Expr::Literal(Literal::Float(a)),
                    BinaryOp::Sub,
                    Expr::Literal(Literal::Float(b)),
                ) => Expr::Literal(Literal::Float(a - b)),
                (
                    Expr::Literal(Literal::Float(a)),
                    BinaryOp::Mul,
                    Expr::Literal(Literal::Float(b)),
                ) => Expr::Literal(Literal::Float(a * b)),
                (
                    Expr::Literal(Literal::Float(a)),
                    BinaryOp::Div,
                    Expr::Literal(Literal::Float(b)),
                ) if *b != 0.0 => Expr::Literal(Literal::Float(a / b)),
                (Expr::Literal(Literal::Bool(true)), BinaryOp::And, _) => r,
                (_, BinaryOp::And, Expr::Literal(Literal::Bool(true))) => l,
                (Expr::Literal(Literal::Bool(false)), BinaryOp::And, _)
                | (_, BinaryOp::And, Expr::Literal(Literal::Bool(false))) => {
                    Expr::Literal(Literal::Bool(false))
                }
                (Expr::Literal(Literal::Bool(false)), BinaryOp::Or, _) => r,
                (_, BinaryOp::Or, Expr::Literal(Literal::Bool(false))) => l,
                (Expr::Literal(Literal::Bool(true)), BinaryOp::Or, _)
                | (_, BinaryOp::Or, Expr::Literal(Literal::Bool(true))) => {
                    Expr::Literal(Literal::Bool(true))
                }
                _ => Expr::BinaryOp {
                    left: Box::new(l),
                    op,
                    right: Box::new(r),
                },
            }
        }
        Expr::Not(inner) => match fold_expr(*inner) {
            Expr::Literal(Literal::Bool(b)) => Expr::Literal(Literal::Bool(!b)),
            other => Expr::Not(Box::new(other)),
        },
        Expr::IsNull(e) => Expr::IsNull(Box::new(fold_expr(*e))),
        Expr::IsNotNull(e) => Expr::IsNotNull(Box::new(fold_expr(*e))),
        Expr::Aggregate { func, arg } => Expr::Aggregate {
            func,
            arg: arg.map(|a| Box::new(fold_expr(*a))),
        },
        other => other,
    }
}

fn fold_constants_plan(plan: LogicalPlan) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan {
            path,
            projection,
            pushed_filters,
        } => LogicalPlan::Scan {
            path,
            projection,
            pushed_filters: pushed_filters.into_iter().map(fold_expr).collect(),
        },
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input: Box::new(fold_constants_plan(*input)),
            predicate: fold_expr(predicate),
        },
        LogicalPlan::Projection { input, items } => LogicalPlan::Projection {
            input: Box::new(fold_constants_plan(*input)),
            items: items
                .into_iter()
                .map(|mut i| {
                    i.expr = fold_expr(i.expr);
                    i
                })
                .collect(),
        },
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => LogicalPlan::HashAggregate {
            input: Box::new(fold_constants_plan(*input)),
            group_by,
            aggr_items: aggr_items
                .into_iter()
                .map(|mut i| {
                    i.expr = fold_expr(i.expr);
                    i
                })
                .collect(),
        },
        LogicalPlan::Sort { input, order_by } => LogicalPlan::Sort {
            input: Box::new(fold_constants_plan(*input)),
            order_by,
        },
        LogicalPlan::Limit { input, limit } => LogicalPlan::Limit {
            input: Box::new(fold_constants_plan(*input)),
            limit,
        },
    }
}

/// Split conjunction (`A AND B AND C`) into individual filter predicates for row-group pruning.
fn split_conjuncts(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
        Expr::BinaryOp {
            left,
            op: BinaryOp::And,
            right,
        } => {
            split_conjuncts(left, out);
            split_conjuncts(right, out);
        }
        other => out.push(other.clone()),
    }
}

/// Rule 2: Predicate Pushdown — attach filter conjuncts directly onto `Scan` so Parquet
/// row groups whose min/max statistics cannot satisfy the predicate are skipped before I/O.
fn push_predicates(plan: LogicalPlan, mut filters: Vec<Expr>) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan {
            path,
            projection,
            mut pushed_filters,
        } => {
            pushed_filters.extend(filters);
            LogicalPlan::Scan {
                path,
                projection,
                pushed_filters,
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            split_conjuncts(&predicate, &mut filters);
            LogicalPlan::Filter {
                input: Box::new(push_predicates(*input, filters)),
                predicate,
            }
        }
        LogicalPlan::Projection { input, items } => LogicalPlan::Projection {
            input: Box::new(push_predicates(*input, filters)),
            items,
        },
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => LogicalPlan::HashAggregate {
            input: Box::new(push_predicates(*input, filters)),
            group_by,
            aggr_items,
        },
        LogicalPlan::Sort { input, order_by } => LogicalPlan::Sort {
            input: Box::new(push_predicates(*input, filters)),
            order_by,
        },
        LogicalPlan::Limit { input, limit } => LogicalPlan::Limit {
            input: Box::new(push_predicates(*input, filters)),
            limit,
        },
    }
}

/// Rule 3: Projection Pushdown — collect the exact set of referenced columns across the plan
/// so `Scan` only decodes required columns from Parquet/CSV.
fn collect_required_cols(plan: &LogicalPlan, cols: &mut BTreeSet<String>, needs_all: &mut bool) {
    match plan {
        LogicalPlan::Scan { pushed_filters, .. } => {
            for f in pushed_filters {
                f.collect_columns(cols);
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            predicate.collect_columns(cols);
            collect_required_cols(input, cols, needs_all);
        }
        LogicalPlan::Projection { input, items } => {
            for item in items {
                if matches!(item.expr, Expr::Wildcard) {
                    *needs_all = true;
                } else {
                    item.expr.collect_columns(cols);
                }
            }
            collect_required_cols(input, cols, needs_all);
        }
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => {
            for g in group_by {
                cols.insert(g.clone());
            }
            for item in aggr_items {
                item.expr.collect_columns(cols);
            }
            collect_required_cols(input, cols, needs_all);
        }
        LogicalPlan::Sort { input, order_by } => {
            // Order-by may reference output aliases or source columns; collect source columns underneath.
            let _ = order_by;
            collect_required_cols(input, cols, needs_all);
        }
        LogicalPlan::Limit { input, .. } => collect_required_cols(input, cols, needs_all),
    }
}

fn apply_projection_pushdown(plan: LogicalPlan, proj: Vec<String>) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan {
            path,
            pushed_filters,
            ..
        } => LogicalPlan::Scan {
            path,
            projection: Some(proj),
            pushed_filters,
        },
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input: Box::new(apply_projection_pushdown(*input, proj)),
            predicate,
        },
        LogicalPlan::Projection { input, items } => LogicalPlan::Projection {
            input: Box::new(apply_projection_pushdown(*input, proj)),
            items,
        },
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => LogicalPlan::HashAggregate {
            input: Box::new(apply_projection_pushdown(*input, proj)),
            group_by,
            aggr_items,
        },
        LogicalPlan::Sort { input, order_by } => LogicalPlan::Sort {
            input: Box::new(apply_projection_pushdown(*input, proj)),
            order_by,
        },
        LogicalPlan::Limit { input, limit } => LogicalPlan::Limit {
            input: Box::new(apply_projection_pushdown(*input, proj)),
            limit,
        },
    }
}
