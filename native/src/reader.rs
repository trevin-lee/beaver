//! Parallel Parquet column reader producing flat buffers.
//!
//! A read request is a list of (path, row_start, row_stop) slices; each slice is split into
//! row-group tasks that are decoded in parallel and concatenated in request order.
//! - list columns -> float32 content + int64 offsets (values cast to f32)
//! - scalar columns -> f32 / f64 / i64 / bool, keeping the source kind

use std::fs::File;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::metadata::ParquetMetaData;
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    Jagged {
        content: Vec<f32>,
        offsets: Vec<i64>,
    },
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

pub type Result<T> = std::result::Result<T, String>;

fn meta(path: &str) -> Result<Arc<ParquetMetaData>> {
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let b = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| format!("{path}: {e}"))?;
    Ok(b.metadata().clone())
}

/// Total number of rows in a parquet file.
pub fn num_rows(path: &str) -> Result<i64> {
    Ok(meta(path)?.file_metadata().num_rows())
}

struct Task {
    path: String,
    row_group: usize,
    local_start: usize,
    local_stop: usize,
}

fn plan(slices: &[(String, i64, i64)]) -> Result<Vec<Task>> {
    let mut tasks = Vec::new();
    for (path, start, stop) in slices {
        let md = meta(path)?;
        let mut first = 0i64;
        for (rg, g) in md.row_groups().iter().enumerate() {
            let last = first + g.num_rows();
            let (a, b) = ((*start).max(first), (*stop).min(last));
            if a < b {
                tasks.push(Task {
                    path: path.clone(),
                    row_group: rg,
                    local_start: (a - first) as usize,
                    local_stop: (b - first) as usize,
                });
            }
            first = last;
        }
    }
    Ok(tasks)
}

fn values_f32(arr: &ArrayRef) -> Result<Vec<f32>> {
    let a = arr.as_ref();
    let out: Vec<f32> = match a.data_type() {
        DataType::Float32 => a.as_primitive::<Float32Type>().values().to_vec(),
        DataType::Float64 => a
            .as_primitive::<Float64Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::Int8 => a
            .as_primitive::<Int8Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::Int16 => a
            .as_primitive::<Int16Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::Int32 => a
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::Int64 => a
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::UInt8 => a
            .as_primitive::<UInt8Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::UInt32 => a
            .as_primitive::<UInt32Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DataType::Boolean => {
            let b = a.as_boolean();
            (0..b.len())
                .map(|i| if b.value(i) { 1.0 } else { 0.0 })
                .collect()
        }
        t => return Err(format!("unsupported list value type {t}")),
    };
    Ok(out)
}

fn convert(arr: &ArrayRef, name: &str) -> Result<Column> {
    if arr.null_count() > 0 {
        return Err(format!(
            "column '{name}' has nulls (not supported by the native reader)"
        ));
    }
    let a = arr.as_ref();
    Ok(match a.data_type() {
        DataType::List(_) => {
            let l = a.as_list::<i32>();
            if l.values().null_count() > 0 {
                return Err(format!("column '{name}' has null list elements"));
            }
            let offs = l.value_offsets();
            let base = offs[0];
            let content = values_f32(l.values())?;
            let content = content[base as usize..offs[offs.len() - 1] as usize].to_vec();
            Column::Jagged {
                content,
                offsets: offs.iter().map(|&o| (o - base) as i64).collect(),
            }
        }
        DataType::LargeList(_) => {
            let l = a.as_list::<i64>();
            let offs = l.value_offsets();
            let base = offs[0];
            let content = values_f32(l.values())?;
            let content = content[base as usize..offs[offs.len() - 1] as usize].to_vec();
            Column::Jagged {
                content,
                offsets: offs.iter().map(|&o| o - base).collect(),
            }
        }
        DataType::Float32 => Column::F32(a.as_primitive::<Float32Type>().values().to_vec()),
        DataType::Float64 => Column::F64(a.as_primitive::<Float64Type>().values().to_vec()),
        DataType::Int8 => Column::I64(
            a.as_primitive::<Int8Type>()
                .values()
                .iter()
                .map(|&v| v as i64)
                .collect(),
        ),
        DataType::Int16 => Column::I64(
            a.as_primitive::<Int16Type>()
                .values()
                .iter()
                .map(|&v| v as i64)
                .collect(),
        ),
        DataType::Int32 => Column::I64(
            a.as_primitive::<Int32Type>()
                .values()
                .iter()
                .map(|&v| v as i64)
                .collect(),
        ),
        DataType::Int64 => Column::I64(a.as_primitive::<Int64Type>().values().to_vec()),
        DataType::UInt8 => Column::I64(
            a.as_primitive::<UInt8Type>()
                .values()
                .iter()
                .map(|&v| v as i64)
                .collect(),
        ),
        DataType::Boolean => {
            let b = a.as_boolean();
            Column::Bool((0..b.len()).map(|i| b.value(i)).collect())
        }
        t => return Err(format!("column '{name}': unsupported type {t}")),
    })
}

fn read_task(t: &Task, columns: &[String]) -> Result<Vec<Column>> {
    let f = File::open(&t.path).map_err(|e| format!("{}: {e}", t.path))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| e.to_string())?;
    let schema = builder.schema().clone();
    let roots: Vec<usize> = columns
        .iter()
        .map(|c| {
            schema
                .index_of(c)
                .map_err(|_| format!("{}: no column '{c}'", t.path))
        })
        .collect::<Result<_>>()?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots.iter().copied());
    let nrows = builder.metadata().row_group(t.row_group).num_rows() as usize;
    let reader = builder
        .with_projection(mask)
        .with_row_groups(vec![t.row_group])
        .with_batch_size(nrows.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let batch = if batches.len() == 1 {
        batches.into_iter().next().unwrap()
    } else {
        arrow_select_concat(&batches)?
    };
    let batch = batch.slice(t.local_start, t.local_stop - t.local_start);
    columns
        .iter()
        .map(|c| {
            let col = batch
                .column_by_name(c)
                .ok_or_else(|| format!("missing column {c}"))?;
            convert(col, c)
        })
        .collect()
}

fn arrow_select_concat(batches: &[RecordBatch]) -> Result<RecordBatch> {
    // with batch_size == row group size there is exactly one batch; keep a clear error otherwise
    Err(format!(
        "unexpected {} batches for one row group",
        batches.len()
    ))
}

fn concat(parts: Vec<Column>, name: &str) -> Result<Column> {
    let mut it = parts.into_iter();
    let first = it
        .next()
        .ok_or_else(|| format!("no data for column '{name}'"))?;
    let mut acc = first;
    for p in it {
        acc = match (acc, p) {
            (
                Column::Jagged {
                    mut content,
                    mut offsets,
                },
                Column::Jagged {
                    content: c2,
                    offsets: o2,
                },
            ) => {
                let shift = *offsets.last().unwrap();
                offsets.extend(o2.iter().skip(1).map(|o| o + shift));
                content.extend_from_slice(&c2);
                Column::Jagged { content, offsets }
            }
            (Column::F32(mut a), Column::F32(b)) => {
                a.extend_from_slice(&b);
                Column::F32(a)
            }
            (Column::F64(mut a), Column::F64(b)) => {
                a.extend_from_slice(&b);
                Column::F64(a)
            }
            (Column::I64(mut a), Column::I64(b)) => {
                a.extend_from_slice(&b);
                Column::I64(a)
            }
            (Column::Bool(mut a), Column::Bool(b)) => {
                a.extend_from_slice(&b);
                Column::Bool(a)
            }
            _ => return Err(format!("column '{name}' changes type between files")),
        };
    }
    Ok(acc)
}

/// Read `columns` for the given (path, start, stop) slices, in order, decoding row groups in parallel.
pub fn read(slices: &[(String, i64, i64)], columns: &[String]) -> Result<Vec<Column>> {
    let tasks = plan(slices)?;
    if tasks.is_empty() {
        return Err("empty read".into());
    }
    let per_task: Vec<Vec<Column>> = tasks
        .par_iter()
        .map(|t| read_task(t, columns))
        .collect::<Result<_>>()?;
    let mut by_col: Vec<Vec<Column>> = (0..columns.len())
        .map(|_| Vec::with_capacity(per_task.len()))
        .collect();
    for cols in per_task {
        for (i, c) in cols.into_iter().enumerate() {
            by_col[i].push(c);
        }
    }
    by_col
        .into_iter()
        .zip(columns)
        .map(|(parts, name)| concat(parts, name))
        .collect()
}
