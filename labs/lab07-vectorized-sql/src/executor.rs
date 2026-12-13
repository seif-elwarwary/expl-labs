use crate::optimizer::{optimize, OptimizerConfig};
use crate::parser::{parse_sql, AggFunc, BinaryOp, Expr, Literal, OrderByExpr, SelectItem, SqlError};
use crate::plan::{build_logical_plan, format_plan, LogicalPlan};
use arrow::array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray,
};
use arrow::compute::filter_record_batch;
use arrow::csv::ReaderBuilder;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::file::properties::WriterProperties;
use parquet::file::statistics::Statistics;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const VECTOR_BATCH_SIZE: usize = 4096;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum ScalarValue {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
}

impl ScalarValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ScalarValue::Int(i) => Some(*i as f64),
            ScalarValue::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn display(&self) -> String {
        match self {
            ScalarValue::Int(i) => i.to_string(),
            ScalarValue::Float(f) => format!("{f:.4}"),
            ScalarValue::Str(s) => s.clone(),
            ScalarValue::Bool(b) => b.to_string(),
            ScalarValue::Null => "NULL".into(),
        }
    }

    fn cmp_total(&self, other: &Self) -> Ordering {
        match (self, other) {
            (ScalarValue::Null, ScalarValue::Null) => Ordering::Equal,
            (ScalarValue::Null, _) => Ordering::Less,
            (_, ScalarValue::Null) => Ordering::Greater,
            (ScalarValue::Int(a), ScalarValue::Int(b)) => a.cmp(b),
            (ScalarValue::Float(a), ScalarValue::Float(b)) => {
                a.partial_cmp(b).unwrap_or(Ordering::Equal)
            }
            (ScalarValue::Int(a), ScalarValue::Float(b)) => {
                (*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal)
            }
            (ScalarValue::Float(a), ScalarValue::Int(b)) => {
                a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal)
            }
            (ScalarValue::Str(a), ScalarValue::Str(b)) => a.cmp(b),
            (ScalarValue::Bool(a), ScalarValue::Bool(b)) => a.cmp(b),
            _ => self.display().cmp(&other.display()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GroupKeyVal {
    Int(i64),
    FloatBits(u64),
    Str(String),
    Bool(bool),
    Null,
}

impl GroupKeyVal {
    fn from_scalar(s: &ScalarValue) -> Self {
        match s {
            ScalarValue::Int(i) => Self::Int(*i),
            ScalarValue::Float(f) => Self::FloatBits(f.to_bits()),
            ScalarValue::Str(v) => Self::Str(v.clone()),
            ScalarValue::Bool(b) => Self::Bool(*b),
            ScalarValue::Null => Self::Null,
        }
    }

    fn to_scalar(&self) -> ScalarValue {
        match self {
            Self::Int(i) => ScalarValue::Int(*i),
            Self::FloatBits(b) => ScalarValue::Float(f64::from_bits(*b)),
            Self::Str(s) => ScalarValue::Str(s.clone()),
            Self::Bool(b) => ScalarValue::Bool(*b),
            Self::Null => ScalarValue::Null,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ExecutionMetrics {
    pub rows_scanned: usize,
    pub rows_returned: usize,
    pub row_groups_total: usize,
    pub row_groups_pruned: usize,
    pub columns_read: usize,
    pub total_columns: usize,
    pub bytes_read: u64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone)]
pub struct QueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<ScalarValue>>,
    pub metrics: ExecutionMetrics,
    pub explain_text: Option<String>,
}

pub fn execute_sql(sql: &str, opt_cfg: OptimizerConfig) -> Result<QueryResult, SqlError> {
    let parsed = parse_sql(sql)?;
    let unoptimized = build_logical_plan(&parsed);
    let optimized = optimize(unoptimized.clone(), opt_cfg);

    if parsed.explain {
        let explain_text = format!(
            "== Unoptimized Logical Plan ==\n{}\n== Optimized Logical Plan ==\n{}",
            format_plan(&unoptimized),
            format_plan(&optimized)
        );
        return Ok(QueryResult {
            columns: vec!["plan".into()],
            rows: vec![vec![ScalarValue::Str(explain_text.clone())]],
            metrics: ExecutionMetrics::default(),
            explain_text: Some(explain_text),
        });
    }

    execute_query(&optimized)
}

pub fn execute_query(plan: &LogicalPlan) -> Result<QueryResult, SqlError> {
    let t0 = Instant::now();
    let mut metrics = ExecutionMetrics::default();
    let (columns, rows) = eval_plan(plan, &mut metrics)?;
    metrics.rows_returned = rows.len();
    metrics.wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(QueryResult {
        columns,
        rows,
        metrics,
        explain_text: None,
    })
}

fn eval_plan(
    plan: &LogicalPlan,
    metrics: &mut ExecutionMetrics,
) -> Result<(Vec<String>, Vec<Vec<ScalarValue>>), SqlError> {
    match plan {
        LogicalPlan::Limit { input, limit } => {
            let (cols, mut rows) = eval_plan(input, metrics)?;
            rows.truncate(*limit);
            Ok((cols, rows))
        }
        LogicalPlan::Sort { input, order_by } => {
            let (cols, mut rows) = eval_plan(input, metrics)?;
            sort_rows(&cols, &mut rows, order_by)?;
            Ok((cols, rows))
        }
        LogicalPlan::Projection { input, items } => {
            let batches = eval_to_batches(input, metrics)?;
            eval_projection(&batches, items)
        }
        LogicalPlan::HashAggregate {
            input,
            group_by,
            aggr_items,
        } => {
            let batches = eval_to_batches(input, metrics)?;
            eval_hash_aggregate(&batches, group_by, aggr_items)
        }
        LogicalPlan::Filter { .. } | LogicalPlan::Scan { .. } => {
            let batches = eval_to_batches(plan, metrics)?;
            batches_to_rows(&batches)
        }
    }
}

fn eval_to_batches(
    plan: &LogicalPlan,
    metrics: &mut ExecutionMetrics,
) -> Result<Vec<RecordBatch>, SqlError> {
    match plan {
        LogicalPlan::Scan {
            path,
            projection,
            pushed_filters,
        } => scan_file(path, projection.as_deref(), pushed_filters, metrics),
        LogicalPlan::Filter { input, predicate } => {
            let input_batches = eval_to_batches(input, metrics)?;
            let mut out = Vec::with_capacity(input_batches.len());
            for batch in input_batches {
                if batch.num_rows() == 0 {
                    out.push(batch);
                    continue;
                }
                let mask = eval_bool_vector(&batch, predicate)?;
                let filtered = filter_record_batch(&batch, &mask)
                    .map_err(|e| SqlError::Execution(e.to_string()))?;
                if filtered.num_rows() > 0 {
                    out.push(filtered);
                }
            }
            Ok(out)
        }
        other => Err(SqlError::Execution(format!(
            "unexpected plan node in batch pipeline: {other:?}"
        ))),
    }
}

fn scan_file(
    path: &str,
    projection: Option<&[String]>,
    pushed_filters: &[Expr],
    metrics: &mut ExecutionMetrics,
) -> Result<Vec<RecordBatch>, SqlError> {
    let p = Path::new(path);
    if !p.exists() {
        return Err(SqlError::Execution(format!("file not found: {path}")));
    }
    if path.ends_with(".parquet") {
        scan_parquet(p, projection, pushed_filters, metrics)
    } else if path.ends_with(".csv") {
        scan_csv(p, projection, metrics)
    } else {
        Err(SqlError::Unsupported(format!(
            "only .parquet and .csv files supported, got {path}"
        )))
    }
}

fn scan_parquet(
    path: &Path,
    projection: Option<&[String]>,
    pushed_filters: &[Expr],
    metrics: &mut ExecutionMetrics,
) -> Result<Vec<RecordBatch>, SqlError> {
    let file = File::open(path).map_err(|e| SqlError::Execution(e.to_string()))?;
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| SqlError::Execution(e.to_string()))?
        .with_batch_size(VECTOR_BATCH_SIZE);

    let metadata = builder.metadata().clone();
    let schema = builder.schema().clone();
    let total_cols = schema.fields().len();
    metrics.total_columns = total_cols;
    metrics.row_groups_total = metadata.num_row_groups();

    // Projection pushdown onto Parquet column chunks!
    let selected_indices: Vec<usize> = match projection {
        Some(cols) => {
            let mut idxs = Vec::with_capacity(cols.len());
            for col in cols {
                let idx = schema
                    .index_of(col)
                    .map_err(|_| SqlError::UnknownColumn(col.clone()))?;
                idxs.push(idx);
            }
            idxs.sort_unstable();
            idxs.dedup();
            idxs
        }
        None => (0..total_cols).collect(),
    };
    metrics.columns_read = selected_indices.len();

    if projection.is_some() {
        let mask = ProjectionMask::roots(builder.parquet_schema(), selected_indices.iter().copied());
        builder = builder.with_projection(mask);
    }

    // Predicate pushdown: evaluate Parquet RowGroup min/max statistics to skip whole row groups!
    let mut keep_rgs = Vec::new();
    for rg_idx in 0..metadata.num_row_groups() {
        let rg = metadata.row_group(rg_idx);
        if row_group_may_match(rg, &schema, pushed_filters)? {
            keep_rgs.push(rg_idx);
            // Accurately sum compressed bytes read ONLY for kept row groups and projected columns!
            for &col_idx in &selected_indices {
                metrics.bytes_read += rg.column(col_idx).compressed_size().max(0) as u64;
            }
        } else {
            metrics.row_groups_pruned += 1;
        }
    }

    builder = builder.with_row_groups(keep_rgs);
    let reader = builder
        .build()
        .map_err(|e| SqlError::Execution(e.to_string()))?;

    let mut batches = Vec::new();
    for b in reader {
        let batch = b.map_err(|e| SqlError::Execution(e.to_string()))?;
        metrics.rows_scanned += batch.num_rows();
        batches.push(batch);
    }
    Ok(batches)
}

/// Evaluate row-group min/max statistics against pushed filter conjuncts.
/// Returns `false` ONLY when it is mathematically impossible for any row in the
/// row group to satisfy the predicate.
fn row_group_may_match(
    rg: &parquet::file::metadata::RowGroupMetaData,
    schema: &Schema,
    filters: &[Expr],
) -> Result<bool, SqlError> {
    for expr in filters {
        let Expr::BinaryOp { left, op, right } = expr else {
            continue;
        };
        let (col_name, cmp_op, lit) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(c), Expr::Literal(l)) => (c, *op, l),
            (Expr::Literal(l), Expr::Column(c)) => (c, flip_op(*op), l),
            _ => continue,
        };
        let Ok(col_idx) = schema.index_of(col_name) else {
            return Err(SqlError::UnknownColumn(col_name.clone()));
        };
        let Some(stats) = rg.column(col_idx).statistics() else {
            continue;
        };
        match (stats, lit) {
            (Statistics::Int64(s), Literal::Int(v)) => {
                if let (Some(&min), Some(&max)) = (s.min_opt(), s.max_opt()) {
                    let keep = match cmp_op {
                        BinaryOp::Eq => *v >= min && *v <= max,
                        BinaryOp::Gt => max > *v,
                        BinaryOp::GtEq => max >= *v,
                        BinaryOp::Lt => min < *v,
                        BinaryOp::LtEq => min <= *v,
                        _ => true,
                    };
                    if !keep {
                        return Ok(false);
                    }
                }
            }
            (Statistics::Double(s), Literal::Float(v)) => {
                if let (Some(&min), Some(&max)) = (s.min_opt(), s.max_opt()) {
                    let keep = match cmp_op {
                        BinaryOp::Eq => *v >= min && *v <= max,
                        BinaryOp::Gt => max > *v,
                        BinaryOp::GtEq => max >= *v,
                        BinaryOp::Lt => min < *v,
                        BinaryOp::LtEq => min <= *v,
                        _ => true,
                    };
                    if !keep {
                        return Ok(false);
                    }
                }
            }
            (Statistics::Double(s), Literal::Int(v)) => {
                let vf = *v as f64;
                if let (Some(&min), Some(&max)) = (s.min_opt(), s.max_opt()) {
                    let keep = match cmp_op {
                        BinaryOp::Eq => vf >= min && vf <= max,
                        BinaryOp::Gt => max > vf,
                        BinaryOp::GtEq => max >= vf,
                        BinaryOp::Lt => min < vf,
                        BinaryOp::LtEq => min <= vf,
                        _ => true,
                    };
                    if !keep {
                        return Ok(false);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(true)
}

fn flip_op(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::LtEq => BinaryOp::GtEq,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::GtEq => BinaryOp::LtEq,
        other => other,
    }
}

fn scan_csv(
    path: &Path,
    projection: Option<&[String]>,
    metrics: &mut ExecutionMetrics,
) -> Result<Vec<RecordBatch>, SqlError> {
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let (schema, _) = arrow::csv::reader::Format::default()
        .with_header(true)
        .infer_schema(File::open(path).map_err(|e| SqlError::Execution(e.to_string()))?, Some(256))
        .map_err(|e| SqlError::Execution(e.to_string()))?;

    let schema = Arc::new(schema);
    metrics.total_columns = schema.fields().len();
    metrics.bytes_read = file_len;

    let mut builder = ReaderBuilder::new(Arc::clone(&schema))
        .with_header(true)
        .with_batch_size(VECTOR_BATCH_SIZE);

    if let Some(cols) = projection {
        let mut idxs = Vec::with_capacity(cols.len());
        for c in cols {
            let idx = schema
                .index_of(c)
                .map_err(|_| SqlError::UnknownColumn(c.clone()))?;
            idxs.push(idx);
        }
        idxs.sort_unstable();
        idxs.dedup();
        metrics.columns_read = idxs.len();
        builder = builder.with_projection(idxs);
    } else {
        metrics.columns_read = metrics.total_columns;
    }

    let reader = builder
        .build(File::open(path).map_err(|e| SqlError::Execution(e.to_string()))?)
        .map_err(|e| SqlError::Execution(e.to_string()))?;

    let mut batches = Vec::new();
    for b in reader {
        let batch = b.map_err(|e| SqlError::Execution(e.to_string()))?;
        metrics.rows_scanned += batch.num_rows();
        batches.push(batch);
    }
    Ok(batches)
}

/// Vectorized expression evaluator operating directly on Arrow typed column slices.
fn eval_expr_vector(batch: &RecordBatch, expr: &Expr) -> Result<ArrayRef, SqlError> {
    let n = batch.num_rows();
    match expr {
        Expr::Column(name) => {
            let idx = batch
                .schema()
                .index_of(name)
                .map_err(|_| SqlError::UnknownColumn(name.clone()))?;
            Ok(batch.column(idx).clone())
        }
        Expr::Literal(lit) => Ok(match lit {
            Literal::Int(v) => Arc::new(Int64Array::from(vec![*v; n])),
            Literal::Float(v) => Arc::new(Float64Array::from(vec![*v; n])),
            Literal::Str(s) => Arc::new(StringArray::from(vec![s.as_str(); n])),
            Literal::Bool(b) => Arc::new(BooleanArray::from(vec![*b; n])),
            Literal::Null => Arc::new(Int64Array::from(vec![None; n])),
        }),
        Expr::IsNull(inner) => {
            let arr = eval_expr_vector(batch, inner)?;
            let out: BooleanArray = (0..n).map(|i| Some(arr.is_null(i))).collect();
            Ok(Arc::new(out))
        }
        Expr::IsNotNull(inner) => {
            let arr = eval_expr_vector(batch, inner)?;
            let out: BooleanArray = (0..n).map(|i| Some(!arr.is_null(i))).collect();
            Ok(Arc::new(out))
        }
        Expr::Not(inner) => {
            let b = eval_bool_vector(batch, inner)?;
            let out: BooleanArray = (0..n)
                .map(|i| if b.is_null(i) { None } else { Some(!b.value(i)) })
                .collect();
            Ok(Arc::new(out))
        }
        Expr::BinaryOp { left, op, right } => {
            if matches!(op, BinaryOp::And | BinaryOp::Or) {
                let lb = eval_bool_vector(batch, left)?;
                let rb = eval_bool_vector(batch, right)?;
                let out: BooleanArray = (0..n)
                    .map(|i| {
                        let lv = if lb.is_null(i) { None } else { Some(lb.value(i)) };
                        let rv = if rb.is_null(i) { None } else { Some(rb.value(i)) };
                        match op {
                            BinaryOp::And => match (lv, rv) {
                                (Some(false), _) | (_, Some(false)) => Some(false),
                                (Some(true), Some(true)) => Some(true),
                                _ => None,
                            },
                            BinaryOp::Or => match (lv, rv) {
                                (Some(true), _) | (_, Some(true)) => Some(true),
                                (Some(false), Some(false)) => Some(false),
                                _ => None,
                            },
                            _ => unreachable!(),
                        }
                    })
                    .collect();
                return Ok(Arc::new(out));
            }

            let la = eval_expr_vector(batch, left)?;
            let ra = eval_expr_vector(batch, right)?;
            eval_binary_arrays(&la, *op, &ra)
        }
        other => Err(SqlError::Unsupported(format!(
            "cannot evaluate {other:?} in vectorized row context"
        ))),
    }
}

fn eval_bool_vector(batch: &RecordBatch, expr: &Expr) -> Result<BooleanArray, SqlError> {
    let arr = eval_expr_vector(batch, expr)?;
    arr.as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| {
            SqlError::TypeMismatch(format!(
                "expected boolean predicate, got {:?}",
                arr.data_type()
            ))
        })
}

/// Tight typed slice loops (SIMD auto-vectorizable) over Arrow arrays.
fn eval_binary_arrays(la: &ArrayRef, op: BinaryOp, ra: &ArrayRef) -> Result<ArrayRef, SqlError> {
    let n = la.len();
    match (la.data_type(), ra.data_type()) {
        (DataType::Int64, DataType::Int64) => {
            let l = la.as_any().downcast_ref::<Int64Array>().unwrap();
            let r = ra.as_any().downcast_ref::<Int64Array>().unwrap();
            if is_cmp(op) {
                let out: BooleanArray = (0..n)
                    .map(|i| {
                        if l.is_null(i) || r.is_null(i) {
                            None
                        } else {
                            Some(cmp_i64(l.value(i), op, r.value(i)))
                        }
                    })
                    .collect();
                Ok(Arc::new(out))
            } else {
                let out: Int64Array = (0..n)
                    .map(|i| {
                        if l.is_null(i) || r.is_null(i) {
                            None
                        } else {
                            arith_i64(l.value(i), op, r.value(i))
                        }
                    })
                    .collect();
                Ok(Arc::new(out))
            }
        }
        (DataType::Float64, DataType::Float64)
        | (DataType::Int64, DataType::Float64)
        | (DataType::Float64, DataType::Int64) => {
            let lf = to_f64_vec(la);
            let rf = to_f64_vec(ra);
            if is_cmp(op) {
                let out: BooleanArray = (0..n)
                    .map(|i| match (lf[i], rf[i]) {
                        (Some(a), Some(b)) => Some(cmp_f64(a, op, b)),
                        _ => None,
                    })
                    .collect();
                Ok(Arc::new(out))
            } else {
                let out: Float64Array = (0..n)
                    .map(|i| match (lf[i], rf[i]) {
                        (Some(a), Some(b)) => arith_f64(a, op, b),
                        _ => None,
                    })
                    .collect();
                Ok(Arc::new(out))
            }
        }
        (DataType::Utf8, DataType::Utf8) => {
            if !is_cmp(op) {
                return Err(SqlError::TypeMismatch(format!(
                    "arithmetic op {op:?} not valid on Utf8 strings"
                )));
            }
            let l = la.as_any().downcast_ref::<StringArray>().unwrap();
            let r = ra.as_any().downcast_ref::<StringArray>().unwrap();
            let out: BooleanArray = (0..n)
                .map(|i| {
                    if l.is_null(i) || r.is_null(i) {
                        None
                    } else {
                        Some(cmp_str(l.value(i), op, r.value(i)))
                    }
                })
                .collect();
            Ok(Arc::new(out))
        }
        (DataType::Boolean, DataType::Boolean) if matches!(op, BinaryOp::Eq | BinaryOp::Neq) => {
            let l = la.as_any().downcast_ref::<BooleanArray>().unwrap();
            let r = ra.as_any().downcast_ref::<BooleanArray>().unwrap();
            let out: BooleanArray = (0..n)
                .map(|i| {
                    if l.is_null(i) || r.is_null(i) {
                        None
                    } else {
                        Some(if op == BinaryOp::Eq {
                            l.value(i) == r.value(i)
                        } else {
                            l.value(i) != r.value(i)
                        })
                    }
                })
                .collect();
            Ok(Arc::new(out))
        }
        (dt1, dt2) => Err(SqlError::TypeMismatch(format!(
            "cannot apply {op:?} to {dt1:?} and {dt2:?}"
        ))),
    }
}

fn is_cmp(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq | BinaryOp::Neq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq
    )
}

fn cmp_i64(a: i64, op: BinaryOp, b: i64) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::Neq => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => false,
    }
}

fn arith_i64(a: i64, op: BinaryOp, b: i64) -> Option<i64> {
    match op {
        BinaryOp::Add => Some(a.saturating_add(b)),
        BinaryOp::Sub => Some(a.saturating_sub(b)),
        BinaryOp::Mul => Some(a.saturating_mul(b)),
        BinaryOp::Div => {
            if b == 0 {
                None
            } else {
                Some(a / b)
            }
        }
        _ => None,
    }
}

fn cmp_f64(a: f64, op: BinaryOp, b: f64) -> bool {
    match op {
        BinaryOp::Eq => (a - b).abs() < 1e-12,
        BinaryOp::Neq => (a - b).abs() >= 1e-12,
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => false,
    }
}

fn arith_f64(a: f64, op: BinaryOp, b: f64) -> Option<f64> {
    match op {
        BinaryOp::Add => Some(a + b),
        BinaryOp::Sub => Some(a - b),
        BinaryOp::Mul => Some(a * b),
        BinaryOp::Div => {
            if b == 0.0 {
                None
            } else {
                Some(a / b)
            }
        }
        _ => None,
    }
}

fn cmp_str(a: &str, op: BinaryOp, b: &str) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::Neq => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => false,
    }
}

fn to_f64_vec(arr: &ArrayRef) -> Vec<Option<f64>> {
    match arr.data_type() {
        DataType::Float64 => {
            let a = arr.as_any().downcast_ref::<Float64Array>().unwrap();
            (0..a.len())
                .map(|i| if a.is_null(i) { None } else { Some(a.value(i)) })
                .collect()
        }
        DataType::Int64 => {
            let a = arr.as_any().downcast_ref::<Int64Array>().unwrap();
            (0..a.len())
                .map(|i| {
                    if a.is_null(i) {
                        None
                    } else {
                        Some(a.value(i) as f64)
                    }
                })
                .collect()
        }
        _ => vec![None; arr.len()],
    }
}

fn array_value_at(arr: &ArrayRef, row: usize) -> ScalarValue {
    if arr.is_null(row) {
        return ScalarValue::Null;
    }
    match arr.data_type() {
        DataType::Int64 => ScalarValue::Int(
            arr.as_any().downcast_ref::<Int64Array>().unwrap().value(row),
        ),
        DataType::Float64 => ScalarValue::Float(
            arr.as_any().downcast_ref::<Float64Array>().unwrap().value(row),
        ),
        DataType::Utf8 => ScalarValue::Str(
            arr.as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(row)
                .to_string(),
        ),
        DataType::Boolean => ScalarValue::Bool(
            arr.as_any().downcast_ref::<BooleanArray>().unwrap().value(row),
        ),
        _ => ScalarValue::Null,
    }
}

fn eval_projection(
    batches: &[RecordBatch],
    items: &[SelectItem],
) -> Result<(Vec<String>, Vec<Vec<ScalarValue>>), SqlError> {
    if batches.is_empty() {
        let cols: Vec<String> = items
            .iter()
            .map(|i| i.alias.clone().unwrap_or_else(|| i.expr.display_name()))
            .collect();
        return Ok((cols, Vec::new()));
    }

    // Expand wildcard if present
    let mut expanded_cols = Vec::new();
    let mut expanded_exprs = Vec::new();
    for item in items {
        if matches!(item.expr, Expr::Wildcard) {
            for f in batches[0].schema().fields() {
                expanded_cols.push(f.name().clone());
                expanded_exprs.push(Expr::Column(f.name().clone()));
            }
        } else {
            expanded_cols.push(item.alias.clone().unwrap_or_else(|| item.expr.display_name()));
            expanded_exprs.push(item.expr.clone());
        }
    }

    let mut rows = Vec::new();
    for batch in batches {
        let mut arrays = Vec::with_capacity(expanded_exprs.len());
        for expr in &expanded_exprs {
            arrays.push(eval_expr_vector(batch, expr)?);
        }
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(arrays.len());
            for a in &arrays {
                row.push(array_value_at(a, r));
            }
            rows.push(row);
        }
    }

    Ok((expanded_cols, rows))
}

#[derive(Debug, Clone)]
enum Accumulator {
    Count(i64),
    SumInt(Option<i64>),
    SumFloat(Option<f64>),
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
    Avg { sum: f64, count: i64 },
}

impl Accumulator {
    fn new(func: AggFunc, is_float: bool) -> Self {
        match func {
            AggFunc::Count => Self::Count(0),
            AggFunc::Sum => {
                if is_float {
                    Self::SumFloat(None)
                } else {
                    Self::SumInt(None)
                }
            }
            AggFunc::Min => Self::Min(None),
            AggFunc::Max => Self::Max(None),
            AggFunc::Avg => Self::Avg { sum: 0.0, count: 0 },
        }
    }

    fn update(&mut self, val: &ScalarValue) {
        match self {
            Self::Count(c) => {
                if !matches!(val, ScalarValue::Null) {
                    *c += 1;
                }
            }
            Self::SumInt(acc) => {
                if let ScalarValue::Int(v) = val {
                    *acc = Some(acc.unwrap_or(0) + v);
                } else if let ScalarValue::Float(v) = val {
                    *acc = Some(acc.unwrap_or(0) + (*v as i64));
                }
            }
            Self::SumFloat(acc) => {
                if let Some(v) = val.as_f64() {
                    *acc = Some(acc.unwrap_or(0.0) + v);
                }
            }
            Self::Min(acc) => {
                if !matches!(val, ScalarValue::Null) {
                    match acc {
                        None => *acc = Some(val.clone()),
                        Some(cur) if val.cmp_total(cur) == Ordering::Less => {
                            *acc = Some(val.clone());
                        }
                        _ => {}
                    }
                }
            }
            Self::Max(acc) => {
                if !matches!(val, ScalarValue::Null) {
                    match acc {
                        None => *acc = Some(val.clone()),
                        Some(cur) if val.cmp_total(cur) == Ordering::Greater => {
                            *acc = Some(val.clone());
                        }
                        _ => {}
                    }
                }
            }
            Self::Avg { sum, count } => {
                if let Some(v) = val.as_f64() {
                    *sum += v;
                    *count += 1;
                }
            }
        }
    }

    fn update_count_star(&mut self) {
        if let Self::Count(c) = self {
            *c += 1;
        }
    }

    fn finalize(&self) -> ScalarValue {
        match self {
            Self::Count(c) => ScalarValue::Int(*c),
            Self::SumInt(Some(s)) => ScalarValue::Int(*s),
            Self::SumInt(None) => ScalarValue::Null,
            Self::SumFloat(Some(s)) => ScalarValue::Float(*s),
            Self::SumFloat(None) => ScalarValue::Null,
            Self::Min(v) | Self::Max(v) => v.clone().unwrap_or(ScalarValue::Null),
            Self::Avg { sum, count } => {
                if *count == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float(*sum / (*count as f64))
                }
            }
        }
    }
}

fn eval_hash_aggregate(
    batches: &[RecordBatch],
    group_by: &[String],
    aggr_items: &[SelectItem],
) -> Result<(Vec<String>, Vec<Vec<ScalarValue>>), SqlError> {
    let out_cols: Vec<String> = aggr_items
        .iter()
        .map(|i| i.alias.clone().unwrap_or_else(|| i.expr.display_name()))
        .collect();

    // Identify aggregate specs in aggr_items
    let mut groups: HashMap<Vec<GroupKeyVal>, Vec<Option<Accumulator>>> = HashMap::new();
    let mut group_order: Vec<Vec<GroupKeyVal>> = Vec::new();

    for batch in batches {
        let mut group_arrays = Vec::with_capacity(group_by.len());
        for g in group_by {
            let idx = batch
                .schema()
                .index_of(g)
                .map_err(|_| SqlError::UnknownColumn(g.clone()))?;
            group_arrays.push(batch.column(idx).clone());
        }

        let mut arg_arrays: Vec<Option<ArrayRef>> = Vec::with_capacity(aggr_items.len());
        let mut is_float_flags: Vec<bool> = Vec::with_capacity(aggr_items.len());
        for item in aggr_items {
            match &item.expr {
                Expr::Aggregate { arg: Some(a), .. } => {
                    let arr = eval_expr_vector(batch, a)?;
                    is_float_flags.push(matches!(arr.data_type(), DataType::Float64));
                    arg_arrays.push(Some(arr));
                }
                Expr::Aggregate { arg: None, .. } => {
                    is_float_flags.push(false);
                    arg_arrays.push(None);
                }
                _ => {
                    is_float_flags.push(false);
                    arg_arrays.push(None);
                }
            }
        }

        for r in 0..batch.num_rows() {
            let mut key = Vec::with_capacity(group_arrays.len());
            for ga in &group_arrays {
                key.push(GroupKeyVal::from_scalar(&array_value_at(ga, r)));
            }

            let accs = groups.entry(key.clone()).or_insert_with(|| {
                group_order.push(key);
                aggr_items
                    .iter()
                    .enumerate()
                    .map(|(i, item)| match &item.expr {
                        Expr::Aggregate { func, .. } => {
                            Some(Accumulator::new(*func, is_float_flags[i]))
                        }
                        _ => None,
                    })
                    .collect()
            });

            for (i, item) in aggr_items.iter().enumerate() {
                if let Expr::Aggregate { arg, .. } = &item.expr {
                    let acc = accs[i].as_mut().unwrap();
                    if arg.is_none() {
                        acc.update_count_star();
                    } else {
                        let arr = arg_arrays[i].as_ref().unwrap();
                        acc.update(&array_value_at(arr, r));
                    }
                }
            }
        }
    }

    // SQL semantics: global aggregate (no GROUP BY) over 0 rows still produces 1 row (COUNT=0, SUM=NULL).
    if groups.is_empty() && group_by.is_empty() {
        let key = Vec::new();
        let accs: Vec<Option<Accumulator>> = aggr_items
            .iter()
            .map(|item| match &item.expr {
                Expr::Aggregate { func, .. } => Some(Accumulator::new(*func, false)),
                _ => None,
            })
            .collect();
        group_order.push(key.clone());
        groups.insert(key, accs);
    }

    let mut rows = Vec::with_capacity(group_order.len());
    for key in group_order {
        let accs = &groups[&key];
        let mut row = Vec::with_capacity(aggr_items.len());
        for (i, item) in aggr_items.iter().enumerate() {
            match &item.expr {
                Expr::Aggregate { .. } => row.push(accs[i].as_ref().unwrap().finalize()),
                Expr::Column(c) => {
                    let pos = group_by
                        .iter()
                        .position(|g| g == c)
                        .ok_or_else(|| SqlError::UnknownColumn(c.clone()))?;
                    row.push(key[pos].to_scalar());
                }
                Expr::Literal(l) => row.push(match l {
                    Literal::Int(v) => ScalarValue::Int(*v),
                    Literal::Float(v) => ScalarValue::Float(*v),
                    Literal::Str(s) => ScalarValue::Str(s.clone()),
                    Literal::Bool(b) => ScalarValue::Bool(*b),
                    Literal::Null => ScalarValue::Null,
                }),
                other => {
                    return Err(SqlError::Unsupported(format!(
                        "non-grouped expression in aggregate projection: {other:?}"
                    )))
                }
            }
        }
        rows.push(row);
    }

    Ok((out_cols, rows))
}

fn sort_rows(
    cols: &[String],
    rows: &mut [Vec<ScalarValue>],
    order_by: &[OrderByExpr],
) -> Result<(), SqlError> {
    let mut keys = Vec::with_capacity(order_by.len());
    for ob in order_by {
        let name = match &ob.expr {
            Expr::Column(c) => c.clone(),
            other => other.display_name(),
        };
        let idx = cols
            .iter()
            .position(|c| c == &name)
            .ok_or_else(|| SqlError::UnknownColumn(name))?;
        keys.push((idx, ob.asc));
    }

    rows.sort_by(|a, b| {
        for &(idx, asc) in &keys {
            let ord = a[idx].cmp_total(&b[idx]);
            if ord != Ordering::Equal {
                return if asc { ord } else { ord.reverse() };
            }
        }
        Ordering::Equal
    });
    Ok(())
}

fn batches_to_rows(
    batches: &[RecordBatch],
) -> Result<(Vec<String>, Vec<Vec<ScalarValue>>), SqlError> {
    if batches.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let cols: Vec<String> = batches[0]
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.num_rows() {
            let mut row = Vec::with_capacity(b.num_columns());
            for c in 0..b.num_columns() {
                row.push(array_value_at(b.column(c), r));
            }
            rows.push(row);
        }
    }
    Ok((cols, rows))
}

/// Generate a realistic multi-row-group Parquet dataset (e.g., 5,000,000 rows, 8 columns)
/// sorted by `id` so Parquet row-group min/max statistics enable dramatic predicate pushdown.
pub fn generate_benchmark_parquet(path: &Path, total_rows: usize) -> Result<(), SqlError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("amount", DataType::Float64, false),
        Field::new("qty", DataType::Int64, false),
        Field::new("payload_a", DataType::Utf8, false),
        Field::new("payload_b", DataType::Utf8, false),
        Field::new("payload_c", DataType::Int64, false),
        Field::new("payload_d", DataType::Float64, false),
    ]));

    let props = WriterProperties::builder()
        .set_max_row_group_size(100_000)
        .build();
    let file = File::create(path).map_err(|e| SqlError::Execution(e.to_string()))?;
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))
        .map_err(|e| SqlError::Execution(e.to_string()))?;

    let regions = ["us-east", "eu-west", "me-egypt", "ap-south"];
    let chunk = 100_000usize;
    let mut written = 0usize;
    while written < total_rows {
        let len = (total_rows - written).min(chunk);
        let ids: Vec<i64> = (written..written + len).map(|i| i as i64).collect();
        let regs: Vec<&str> = (written..written + len)
            .map(|i| regions[i % regions.len()])
            .collect();
        let amts: Vec<f64> = (written..written + len)
            .map(|i| ((i % 1000) as f64) * 1.5 + 0.25)
            .collect();
        let qtys: Vec<i64> = (written..written + len)
            .map(|i| ((i % 20) + 1) as i64)
            .collect();
        let pa: Vec<&str> = vec!["audit_log_padding_column_alpha_1234567890"; len];
        let pb: Vec<&str> = vec!["historical_traffic_payload_beta_0987654321"; len];
        let pc: Vec<i64> = (written..written + len).map(|i| (i as i64) * 7).collect();
        let pd: Vec<f64> = (written..written + len).map(|i| (i as f64) * 0.01).collect();

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(regs)),
                Arc::new(Float64Array::from(amts)),
                Arc::new(Int64Array::from(qtys)),
                Arc::new(StringArray::from(pa)),
                Arc::new(StringArray::from(pb)),
                Arc::new(Int64Array::from(pc)),
                Arc::new(Float64Array::from(pd)),
            ],
        )
        .map_err(|e| SqlError::Execution(e.to_string()))?;

        writer
            .write(&batch)
            .map_err(|e| SqlError::Execution(e.to_string()))?;
        written += len;
    }

    writer
        .close()
        .map_err(|e| SqlError::Execution(e.to_string()))?;
    Ok(())
}
