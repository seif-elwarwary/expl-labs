use crate::parser::{Expr, OrderByExpr, ParsedQuery, SelectItem};

#[derive(Debug, Clone)]
pub enum LogicalPlan {
    Scan {
        path: String,
        /// Populated by Projection Pushdown (`None` = read all columns).
        projection: Option<Vec<String>>,
        /// Populated by Predicate Pushdown for Parquet row-group min/max pruning.
        pushed_filters: Vec<Expr>,
    },
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expr,
    },
    HashAggregate {
        input: Box<LogicalPlan>,
        group_by: Vec<String>,
        aggr_items: Vec<SelectItem>,
    },
    Projection {
        input: Box<LogicalPlan>,
        items: Vec<SelectItem>,
    },
    Sort {
        input: Box<LogicalPlan>,
        order_by: Vec<OrderByExpr>,
    },
    Limit {
        input: Box<LogicalPlan>,
        limit: usize,
    },
}

pub fn build_logical_plan(q: &ParsedQuery) -> LogicalPlan {
    let mut plan = LogicalPlan::Scan {
        path: q.table_path.clone(),
        projection: None,
        pushed_filters: Vec::new(),
    };

    if let Some(pred) = &q.selection {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate: pred.clone(),
        };
    }

    let has_aggr = !q.group_by.is_empty()
        || q.projection.iter().any(|p| p.expr.contains_aggregate());

    if has_aggr {
        plan = LogicalPlan::HashAggregate {
            input: Box::new(plan),
            group_by: q.group_by.clone(),
            aggr_items: q.projection.clone(),
        };
    } else {
        plan = LogicalPlan::Projection {
            input: Box::new(plan),
            items: q.projection.clone(),
        };
    }

    if !q.order_by.is_empty() {
        plan = LogicalPlan::Sort {
            input: Box::new(plan),
            order_by: q.order_by.clone(),
        };
    }

    if let Some(limit) = q.limit {
        plan = LogicalPlan::Limit {
            input: Box::new(plan),
            limit,
        };
    }

    plan
}

pub fn format_plan(plan: &LogicalPlan) -> String {
    let mut buf = String::new();
    format_plan_indent(plan, 0, &mut buf);
    buf
}

fn format_plan_indent(plan: &LogicalPlan, depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    match plan {
        LogicalPlan::Scan {
            path,
            projection,
            pushed_filters,
        } => {
            let proj_str = match projection {
                Some(cols) => format!("[{}]", cols.join(", ")),
                None => "[ALL]".into(),
            };
            let filt_str = if pushed_filters.is_empty() {
                "none".into()
            } else {
                pushed_filters
                    .iter()
                    .map(|f| f.display_name())
                    .collect::<Vec<_>>()
                    .join(" AND ")
            };
            out.push_str(&format!(
                "{pad}Scan(path={path}, projection={proj_str}, pushed_filters={filt_str})\n"
            ));
        }
        LogicalPlan::Filter { input, predicate } => {
            out.push_str(&format!("{pad}Filter({})\n", predicate.display_name()));
            format_plan_indent(input, depth + 1, out);
        }
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => {
            let items: Vec<String> = aggr_items
                .iter()
                .map(|i| match &i.alias {
                    Some(a) => format!("{} AS {a}", i.expr.display_name()),
                    None => i.expr.display_name(),
                })
                .collect();
            out.push_str(&format!(
                "{pad}HashAggregate(group_by=[{}], aggr=[{}])\n",
                group_by.join(", "),
                items.join(", ")
            ));
            format_plan_indent(input, depth + 1, out);
        }
        LogicalPlan::Projection { input, items } => {
            let cols: Vec<String> = items
                .iter()
                .map(|i| match &i.alias {
                    Some(a) => format!("{} AS {a}", i.expr.display_name()),
                    None => i.expr.display_name(),
                })
                .collect();
            out.push_str(&format!("{pad}Projection([{}])\n", cols.join(", ")));
            format_plan_indent(input, depth + 1, out);
        }
        LogicalPlan::Sort { input, order_by } => {
            let cols: Vec<String> = order_by
                .iter()
                .map(|o| {
                    format!(
                        "{} {}",
                        o.expr.display_name(),
                        if o.asc { "ASC" } else { "DESC" }
                    )
                })
                .collect();
            out.push_str(&format!("{pad}Sort([{}])\n", cols.join(", ")));
            format_plan_indent(input, depth + 1, out);
        }
        LogicalPlan::Limit { input, limit } => {
            out.push_str(&format!("{pad}Limit({limit})\n"));
            format_plan_indent(input, depth + 1, out);
        }
    }
}
