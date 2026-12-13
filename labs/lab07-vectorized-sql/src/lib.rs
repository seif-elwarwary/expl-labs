pub mod executor;
pub mod optimizer;
pub mod parser;
pub mod plan;

pub use executor::{execute_query, execute_sql, generate_benchmark_parquet, ExecutionMetrics, QueryResult, ScalarValue};
pub use optimizer::{optimize, OptimizerConfig};
pub use parser::{parse_sql, AggFunc, BinaryOp, Expr, Literal, OrderByExpr, ParsedQuery, SelectItem, SqlError};
pub use plan::{build_logical_plan, format_plan, LogicalPlan};
