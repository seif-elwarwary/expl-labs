use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use lab07_vectorized_sql::{execute_sql, OptimizerConfig, ScalarValue, SqlError};
use parquet::arrow::arrow_writer::ArrowWriter;
use rusqlite::{types::Value as SqliteVal, Connection};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tempfile::TempDir;

struct FixtureRow {
    id: i64,
    dept: Option<&'static str>,
    age: Option<i64>,
    salary: Option<f64>,
}

fn build_fixture(dir: &Path) -> (String, String, Connection) {
    let rows = vec![
        FixtureRow { id: 1, dept: Some("eng"), age: Some(25), salary: Some(100.0) },
        FixtureRow { id: 2, dept: Some("eng"), age: Some(32), salary: Some(150.5) },
        FixtureRow { id: 3, dept: Some("eng"), age: None, salary: Some(120.0) },
        FixtureRow { id: 4, dept: Some("ops"), age: Some(28), salary: Some(90.0) },
        FixtureRow { id: 5, dept: Some("ops"), age: Some(41), salary: None },
        FixtureRow { id: 6, dept: Some("ops"), age: Some(19), salary: Some(75.0) },
        FixtureRow { id: 7, dept: Some("sales"), age: Some(35), salary: Some(110.0) },
        FixtureRow { id: 8, dept: Some("sales"), age: Some(22), salary: Some(80.0) },
        FixtureRow { id: 9, dept: None, age: Some(50), salary: Some(200.0) },
        FixtureRow { id: 10, dept: Some("eng"), age: Some(29), salary: Some(140.0) },
    ];

    // Write Parquet fixture
    let pq_path = dir.join("emp.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("dept", DataType::Utf8, true),
        Field::new("age", DataType::Int64, true),
        Field::new("salary", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(rows.iter().map(|r| r.id).collect::<Vec<_>>())),
            Arc::new(StringArray::from(rows.iter().map(|r| r.dept).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(rows.iter().map(|r| r.age).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(rows.iter().map(|r| r.salary).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(File::create(&pq_path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    // Write CSV fixture (non-null subset for CSV test)
    let csv_path = dir.join("emp.csv");
    let mut cf = File::create(&csv_path).unwrap();
    writeln!(cf, "id,dept,age,salary").unwrap();
    for r in &rows {
        if let (Some(d), Some(a), Some(s)) = (r.dept, r.age, r.salary) {
            writeln!(cf, "{},{},{},{}", r.id, d, a, s).unwrap();
        }
    }

    // Load identical table into SQLite reference engine
    let conn = Connection::open_in_memory().unwrap();
    conn.execute(
        "CREATE TABLE emp (id INTEGER, dept TEXT, age INTEGER, salary REAL)",
        [],
    )
    .unwrap();
    for r in &rows {
        conn.execute(
            "INSERT INTO emp VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![r.id, r.dept, r.age, r.salary],
        )
        .unwrap();
    }

    (
        pq_path.to_string_lossy().to_string(),
        csv_path.to_string_lossy().to_string(),
        conn,
    )
}

fn run_sqlite(conn: &Connection, sql: &str) -> Vec<Vec<ScalarValue>> {
    let mut stmt = conn.prepare(sql).unwrap();
    let cols = stmt.column_count();
    stmt.query_map([], |row| {
        let mut out = Vec::with_capacity(cols);
        for i in 0..cols {
            let v = match SqliteVal::from(row.get_ref(i).unwrap()) {
                SqliteVal::Null => ScalarValue::Null,
                SqliteVal::Integer(n) => ScalarValue::Int(n),
                SqliteVal::Real(f) => ScalarValue::Float(f),
                SqliteVal::Text(s) => ScalarValue::Str(s),
                SqliteVal::Blob(_) => ScalarValue::Null,
            };
            out.push(v);
        }
        Ok(out)
    })
    .unwrap()
    .map(|r| r.unwrap())
    .collect()
}

fn assert_rows_equal(actual: &[Vec<ScalarValue>], expected: &[Vec<ScalarValue>], query: &str) {
    assert_eq!(actual.len(), expected.len(), "row count mismatch on: {query}");
    for (ri, (ar, er)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(ar.len(), er.len(), "col count mismatch row {ri} on: {query}");
        for (ci, (av, ev)) in ar.iter().zip(er.iter()).enumerate() {
            match (av, ev) {
                (ScalarValue::Float(a), ScalarValue::Float(b)) => {
                    assert!((a - b).abs() < 1e-6, "float mismatch ({a} vs {b}) on {query}");
                }
                (ScalarValue::Int(a), ScalarValue::Float(b)) => {
                    assert!((*a as f64 - b).abs() < 1e-6, "num mismatch on {query}");
                }
                (ScalarValue::Float(a), ScalarValue::Int(b)) => {
                    assert!((a - *b as f64).abs() < 1e-6, "num mismatch on {query}");
                }
                _ => assert_eq!(av, ev, "cell [{ri},{ci}] mismatch on: {query}"),
            }
        }
    }
}

/// Gate 1: 32 canonical differential queries verified against SQLite.
#[test]
fn gate1_differential_32_queries_match_sqlite() {
    let tmp = TempDir::new().unwrap();
    let (pq, csv, conn) = build_fixture(tmp.path());

    let queries = [
        "SELECT id, dept FROM T ORDER BY id ASC",
        "SELECT id FROM T WHERE age > 28 ORDER BY id ASC",
        "SELECT id FROM T WHERE age >= 28 AND age <= 35 ORDER BY id ASC",
        "SELECT id FROM T WHERE age > 18 + 10 ORDER BY id ASC",
        "SELECT id FROM T WHERE dept = 'eng' ORDER BY id ASC",
        "SELECT id FROM T WHERE dept != 'eng' ORDER BY id ASC",
        "SELECT id FROM T WHERE dept = 'eng' OR dept = 'sales' ORDER BY id ASC",
        "SELECT id FROM T WHERE age IS NULL ORDER BY id ASC",
        "SELECT id FROM T WHERE age IS NOT NULL ORDER BY id ASC",
        "SELECT id FROM T WHERE salary IS NULL ORDER BY id ASC",
        "SELECT id FROM T WHERE salary IS NOT NULL AND salary >= 100.0 ORDER BY id ASC",
        "SELECT id FROM T ORDER BY id DESC LIMIT 3",
        "SELECT id, salary FROM T WHERE salary > 80.0 ORDER BY salary DESC LIMIT 4",
        "SELECT COUNT(*) FROM T",
        "SELECT COUNT(age) FROM T",
        "SELECT COUNT(salary) FROM T",
        "SELECT SUM(age) FROM T",
        "SELECT SUM(salary) FROM T",
        "SELECT MIN(age), MAX(age) FROM T",
        "SELECT MIN(salary), MAX(salary) FROM T",
        "SELECT AVG(age) FROM T",
        "SELECT AVG(salary) FROM T",
        "SELECT COUNT(*), SUM(salary) FROM T WHERE id > 999",
        "SELECT dept, COUNT(*) AS c FROM T WHERE dept IS NOT NULL GROUP BY dept ORDER BY dept ASC",
        "SELECT dept, SUM(salary) AS s FROM T WHERE dept IS NOT NULL GROUP BY dept ORDER BY dept ASC",
        "SELECT dept, AVG(salary) AS a FROM T WHERE dept IS NOT NULL GROUP BY dept ORDER BY dept ASC",
        "SELECT dept, MIN(age) AS mn, MAX(age) AS mx FROM T WHERE dept IS NOT NULL GROUP BY dept ORDER BY dept ASC",
        "SELECT dept, COUNT(age) AS c FROM T WHERE dept IS NOT NULL GROUP BY dept ORDER BY c DESC, dept ASC",
        "SELECT id, age + 10 AS next_decade FROM T WHERE age IS NOT NULL ORDER BY id ASC",
        "SELECT id, salary * 2.0 AS doubled FROM T WHERE salary IS NOT NULL ORDER BY id ASC LIMIT 5",
        "SELECT COUNT(*) FROM T WHERE dept = 'eng' AND salary > 50.0 + 60.0",
        "SELECT dept, SUM(age) AS total_age FROM T WHERE age >= 20 AND dept IS NOT NULL GROUP BY dept ORDER BY total_age DESC",
    ];

    assert_eq!(queries.len(), 32);
    for template in queries {
        let our_sql = template.replace("FROM T", &format!("FROM '{pq}'"));
        let sqlite_sql = template.replace("FROM T", "FROM emp");
        let ours_on = execute_sql(&our_sql, OptimizerConfig::all_on()).unwrap();
        let ours_off = execute_sql(&our_sql, OptimizerConfig::all_off()).unwrap();
        let expected = run_sqlite(&conn, &sqlite_sql);
        assert_rows_equal(&ours_on.rows, &expected, template);
        assert_rows_equal(&ours_off.rows, &expected, template);
    }

    // Also verify CSV execution path!
    let csv_res = execute_sql(
        &format!("SELECT dept, COUNT(*) AS c FROM '{csv}' GROUP BY dept ORDER BY dept ASC"),
        OptimizerConfig::all_on(),
    )
    .unwrap();
    assert_eq!(csv_res.rows.len(), 3);
}

/// Gate 3: Robustness against malformed SQL, unknown columns, and type mismatches.
#[test]
fn gate3_structured_errors_without_panics() {
    let tmp = TempDir::new().unwrap();
    let (pq, _, _) = build_fixture(tmp.path());

    let e1 = execute_sql("SELEC * FROM foo", OptimizerConfig::all_on()).unwrap_err();
    assert!(matches!(e1, SqlError::Parse { .. }));

    let e2 = execute_sql(&format!("SELECT bogus FROM '{pq}'"), OptimizerConfig::all_on()).unwrap_err();
    assert!(matches!(e2, SqlError::UnknownColumn(_)));

    let e3 = execute_sql(&format!("SELECT dept + 1 FROM '{pq}'"), OptimizerConfig::all_on()).unwrap_err();
    assert!(matches!(e3, SqlError::TypeMismatch(_)));
}
