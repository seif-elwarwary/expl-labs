use sqlparser::ast::{
    self, BinaryOperator, Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments,
    GroupByExpr, Query, SelectItem as SqlSelectItem, SetExpr, Statement, TableFactor, Value,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SqlError {
    #[error("SQL syntax error at line {line}, col {col}: {message}")]
    Parse {
        line: usize,
        col: usize,
        message: String,
    },
    #[error("unsupported SQL construct: {0}")]
    Unsupported(String),
    #[error("unknown column '{0}'")]
    UnknownColumn(String),
    #[error("type mismatch: {0}")]
    TypeMismatch(String),
    #[error("execution error: {0}")]
    Execution(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Eq,
    Neq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggFunc {
    Count,
    Sum,
    Min,
    Max,
    Avg,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Column(String),
    Literal(Literal),
    BinaryOp {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
    },
    IsNull(Box<Expr>),
    IsNotNull(Box<Expr>),
    Not(Box<Expr>),
    Aggregate {
        func: AggFunc,
        arg: Option<Box<Expr>>, // None for COUNT(*)
    },
    Wildcard,
}

impl Expr {
    pub fn display_name(&self) -> String {
        match self {
            Expr::Column(c) => c.clone(),
            Expr::Literal(l) => format!("{l:?}"),
            Expr::BinaryOp { left, op, right } => {
                format!("({} {:?} {})", left.display_name(), op, right.display_name())
            }
            Expr::IsNull(e) => format!("{} IS NULL", e.display_name()),
            Expr::IsNotNull(e) => format!("{} IS NOT NULL", e.display_name()),
            Expr::Not(e) => format!("NOT {}", e.display_name()),
            Expr::Aggregate { func, arg } => match arg {
                Some(a) => format!("{func:?}({})", a.display_name()),
                None => format!("{func:?}(*)"),
            },
            Expr::Wildcard => "*".into(),
        }
    }

    pub fn collect_columns(&self, out: &mut std::collections::BTreeSet<String>) {
        match self {
            Expr::Column(c) => {
                out.insert(c.clone());
            }
            Expr::BinaryOp { left, right, .. } => {
                left.collect_columns(out);
                right.collect_columns(out);
            }
            Expr::IsNull(e) | Expr::IsNotNull(e) | Expr::Not(e) => e.collect_columns(out),
            Expr::Aggregate { arg: Some(a), .. } => a.collect_columns(out),
            Expr::Aggregate { arg: None, .. } | Expr::Literal(_) | Expr::Wildcard => {}
        }
    }

    pub fn contains_aggregate(&self) -> bool {
        match self {
            Expr::Aggregate { .. } => true,
            Expr::BinaryOp { left, right, .. } => {
                left.contains_aggregate() || right.contains_aggregate()
            }
            Expr::IsNull(e) | Expr::IsNotNull(e) | Expr::Not(e) => e.contains_aggregate(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectItem {
    pub expr: Expr,
    pub alias: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderByExpr {
    pub expr: Expr,
    pub asc: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedQuery {
    pub explain: bool,
    pub table_path: String,
    pub projection: Vec<SelectItem>,
    pub selection: Option<Expr>,
    pub group_by: Vec<String>,
    pub order_by: Vec<OrderByExpr>,
    pub limit: Option<usize>,
}

pub fn parse_sql(sql: &str) -> Result<ParsedQuery, SqlError> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err(SqlError::Parse {
            line: 1,
            col: 1,
            message: "empty SQL input".into(),
        });
    }

    let (explain, body) = if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("EXPLAIN") {
        let rest = trimmed[7..].trim();
        if rest.is_empty() {
            return Err(SqlError::Parse {
                line: 1,
                col: 8,
                message: "EXPLAIN requires a SELECT statement".into(),
            });
        }
        (true, rest)
    } else {
        (false, trimmed)
    };

    let dialect = GenericDialect {};
    let stmts = Parser::parse_sql(&dialect, body).map_err(|e| {
        let msg = e.to_string();
        let (line, col) = extract_line_col(&msg).unwrap_or((1, 1));
        SqlError::Parse {
            line,
            col,
            message: msg,
        }
    })?;

    if stmts.len() != 1 {
        return Err(SqlError::Unsupported(
            "expected a single SELECT statement".into(),
        ));
    }

    match &stmts[0] {
        Statement::Query(q) => lower_query(q, explain),
        other => Err(SqlError::Unsupported(format!(
            "read-only engine only supports SELECT, got {other}"
        ))),
    }
}

fn extract_line_col(msg: &str) -> Option<(usize, usize)> {
    let line_pos = msg.find("Line: ")?;
    let rest = &msg[line_pos + 6..];
    let comma = rest.find(',')?;
    let line = rest[..comma].trim().parse().ok()?;
    let col_pos = rest.find("Column: ")?;
    let col_str: String = rest[col_pos + 8..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let col = col_str.parse().ok()?;
    Some((line, col))
}

fn lower_query(q: &Query, explain: bool) -> Result<ParsedQuery, SqlError> {
    let SetExpr::Select(sel) = q.body.as_ref() else {
        return Err(SqlError::Unsupported("only plain SELECT supported".into()));
    };

    if sel.from.len() != 1 {
        return Err(SqlError::Unsupported(
            "FROM clause must reference exactly one file/table".into(),
        ));
    }
    let table_path = match &sel.from[0].relation {
        TableFactor::Table { name, .. } => name
            .0
            .iter()
            .map(|id| id.value.trim_matches('\'').trim_matches('"').to_string())
            .collect::<Vec<_>>()
            .join("."),
        _ => {
            return Err(SqlError::Unsupported(
                "subqueries/joins in FROM not supported".into(),
            ))
        }
    };

    let mut projection = Vec::new();
    for item in &sel.projection {
        match item {
            SqlSelectItem::UnnamedExpr(e) => projection.push(SelectItem {
                expr: lower_expr(e)?,
                alias: None,
            }),
            SqlSelectItem::ExprWithAlias { expr, alias } => projection.push(SelectItem {
                expr: lower_expr(expr)?,
                alias: Some(alias.value.clone()),
            }),
            SqlSelectItem::Wildcard(_) => projection.push(SelectItem {
                expr: Expr::Wildcard,
                alias: None,
            }),
            other => {
                return Err(SqlError::Unsupported(format!(
                    "unsupported projection item: {other}"
                )))
            }
        }
    }

    let selection = match &sel.selection {
        Some(e) => Some(lower_expr(e)?),
        None => None,
    };

    let group_by = match &sel.group_by {
        GroupByExpr::Expressions(exprs, _) => {
            let mut cols = Vec::new();
            for e in exprs {
                match lower_expr(e)? {
                    Expr::Column(c) => cols.push(c),
                    other => {
                        return Err(SqlError::Unsupported(format!(
                            "GROUP BY only supports column names, got {other:?}"
                        )))
                    }
                }
            }
            cols
        }
        GroupByExpr::All(_) => {
            return Err(SqlError::Unsupported("GROUP BY ALL not supported".into()))
        }
    };

    let mut order_by = Vec::new();
    if let Some(ob) = &q.order_by {
        for o in &ob.exprs {
            order_by.push(OrderByExpr {
                expr: lower_expr(&o.expr)?,
                asc: o.asc.unwrap_or(true),
            });
        }
    }

    let limit = match &q.limit {
        Some(SqlExpr::Value(Value::Number(n, _))) => Some(
            n.parse::<usize>()
                .map_err(|_| SqlError::TypeMismatch(format!("invalid LIMIT value: {n}")))?,
        ),
        Some(other) => {
            return Err(SqlError::TypeMismatch(format!(
                "LIMIT must be a non-negative integer, got {other}"
            )))
        }
        None => None,
    };

    Ok(ParsedQuery {
        explain,
        table_path,
        projection,
        selection,
        group_by,
        order_by,
        limit,
    })
}

fn lower_expr(e: &SqlExpr) -> Result<Expr, SqlError> {
    match e {
        SqlExpr::Identifier(id) => Ok(Expr::Column(id.value.clone())),
        SqlExpr::CompoundIdentifier(ids) => {
            Ok(Expr::Column(ids.last().unwrap().value.clone()))
        }
        SqlExpr::Value(v) => match v {
            Value::Number(n, _) => {
                if let Ok(i) = n.parse::<i64>() {
                    Ok(Expr::Literal(Literal::Int(i)))
                } else if let Ok(f) = n.parse::<f64>() {
                    Ok(Expr::Literal(Literal::Float(f)))
                } else {
                    Err(SqlError::TypeMismatch(format!("invalid number {n}")))
                }
            }
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => {
                Ok(Expr::Literal(Literal::Str(s.clone())))
            }
            Value::Boolean(b) => Ok(Expr::Literal(Literal::Bool(*b))),
            Value::Null => Ok(Expr::Literal(Literal::Null)),
            other => Err(SqlError::Unsupported(format!("literal {other}"))),
        },
        SqlExpr::UnaryOp { op, expr } => match op {
            ast::UnaryOperator::Minus => match lower_expr(expr)? {
                Expr::Literal(Literal::Int(i)) => Ok(Expr::Literal(Literal::Int(-i))),
                Expr::Literal(Literal::Float(f)) => Ok(Expr::Literal(Literal::Float(-f))),
                inner => Ok(Expr::BinaryOp {
                    left: Box::new(Expr::Literal(Literal::Int(0))),
                    op: BinaryOp::Sub,
                    right: Box::new(inner),
                }),
            },
            ast::UnaryOperator::Not => Ok(Expr::Not(Box::new(lower_expr(expr)?))),
            other => Err(SqlError::Unsupported(format!("unary op {other}"))),
        },
        SqlExpr::BinaryOp { left, op, right } => {
            let bop = match op {
                BinaryOperator::Eq => BinaryOp::Eq,
                BinaryOperator::NotEq => BinaryOp::Neq,
                BinaryOperator::Lt => BinaryOp::Lt,
                BinaryOperator::LtEq => BinaryOp::LtEq,
                BinaryOperator::Gt => BinaryOp::Gt,
                BinaryOperator::GtEq => BinaryOp::GtEq,
                BinaryOperator::And => BinaryOp::And,
                BinaryOperator::Or => BinaryOp::Or,
                BinaryOperator::Plus => BinaryOp::Add,
                BinaryOperator::Minus => BinaryOp::Sub,
                BinaryOperator::Multiply => BinaryOp::Mul,
                BinaryOperator::Divide => BinaryOp::Div,
                other => return Err(SqlError::Unsupported(format!("binary op {other}"))),
            };
            Ok(Expr::BinaryOp {
                left: Box::new(lower_expr(left)?),
                op: bop,
                right: Box::new(lower_expr(right)?),
            })
        }
        SqlExpr::Nested(inner) => lower_expr(inner),
        SqlExpr::IsNull(inner) => Ok(Expr::IsNull(Box::new(lower_expr(inner)?))),
        SqlExpr::IsNotNull(inner) => Ok(Expr::IsNotNull(Box::new(lower_expr(inner)?))),
        SqlExpr::Function(func) => {
            let name = func.name.to_string().to_uppercase();
            let agg = match name.as_str() {
                "COUNT" => AggFunc::Count,
                "SUM" => AggFunc::Sum,
                "MIN" => AggFunc::Min,
                "MAX" => AggFunc::Max,
                "AVG" => AggFunc::Avg,
                other => return Err(SqlError::Unsupported(format!("function {other}"))),
            };
            let args = match &func.args {
                FunctionArguments::List(list) => &list.args,
                _ => return Err(SqlError::Unsupported("unexpected function args".into())),
            };
            if args.len() != 1 {
                return Err(SqlError::Unsupported(format!(
                    "{name} expects exactly 1 argument"
                )));
            }
            let arg = match &args[0] {
                FunctionArg::Unnamed(FunctionArgExpr::Wildcard) => None,
                FunctionArg::Unnamed(FunctionArgExpr::Expr(ex)) => Some(Box::new(lower_expr(ex)?)),
                other => {
                    return Err(SqlError::Unsupported(format!(
                        "unsupported aggregate arg: {other}"
                    )))
                }
            };
            Ok(Expr::Aggregate { func: agg, arg })
        }
        other => Err(SqlError::Unsupported(format!("expression: {other}"))),
    }
}
