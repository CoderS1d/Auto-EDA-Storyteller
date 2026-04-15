# EDA Report: smoke_test

## Executive Summary



## Dataset Overview

| Metric | Value |
| ------ | ----- |
| Rows | 200 |
| Columns | 5 |
| Missing data | 1.0% |
| Duplicate rows | 0 |
| Memory | 0.026 MB |

## Column Summary

| Column | Type | Role | Null % | Key Stat |
| ------ | ---- | ---- | ------ | -------- |
| `age` | int64 | numeric | 0.0% | mean=46.5 |
| `income` | float64 | id_like | 5.0% | unique=190 |
| `score` | float64 | numeric | 0.0% | mean=0.516 |
| `label` | str | categorical | 0.0% | top='yes' |
| `region` | str | categorical | 0.0% | top='North' |

## Key Findings

- Column 'income' has 2.0% outliers (4 rows) (e.g. 93707.94, 87762.11).

## Data Story



## Data Quality Warnings

| Column | Issue | Severity |
| ------ | ----- | -------- |
| income | High cardinality (190/200 unique) — suspected identifier; not useful as a feature | MEDIUM |

---
_Generated at 2026-04-15 12:44 · Powered by Ollama + local LLM_