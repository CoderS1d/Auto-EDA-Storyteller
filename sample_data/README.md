# Sample Data

Place your tabular data files here for easy access via the CLI.

## Supported Formats

| Format  | Extension(s)         |
|---------|----------------------|
| CSV     | `.csv`               |
| TSV     | `.tsv`               |
| Excel   | `.xlsx`, `.xls`      |
| JSON    | `.json`              |
| Parquet | `.parquet`           |
| Feather | `.feather`           |

---

## Recommended Test Datasets

These three datasets exercise every feature of the tool and are good for demos.

---

### 1. Titanic Survival — Classification, Nulls, Categoricals

**Why it's great for this tool:** Has a clear binary target (`Survived`), meaningful categoricals
(`Sex`, `Pclass`, `Embarked`), significant nulls in `Age` and `Cabin`, and strong inter-feature
correlations. The LLM story reads naturally because the domain is universally understood.

**What to expect:**
- `Age` flagged with ~20% nulls
- `Cabin` flagged with ~77% nulls (high-severity warning)
- `Sex` / `Pclass` class-imbalance report
- Correlation between `Pclass` ↔ `Fare`
- Problem type hinted as `binary_classification`

**Direct download (raw CSV):**
```
https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
```

```bash
curl -o sample_data/titanic.csv \
  https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
python app.py analyze sample_data/titanic.csv
```

---

### 2. Boston Housing — Regression, Correlations, Outliers

**Why it's great for this tool:** All-numeric dataset with strong multi-collinearity, heavy
right-skew in `CRIM` and `B`, and outlier-prone columns (`CHAS` is binary-encoded as int).
Ideal for exercising the correlation heatmap and the skewness report.

**What to expect:**
- High correlation pairs: `TAX` ↔ `RAD`, `DIS` ↔ `AGE`, `NOX` ↔ `INDUS`
- `CRIM` flagged as severely right-skewed with IQR outliers
- `CHAS` flagged as low-cardinality numeric (potential boolean)
- Problem type hinted as `regression`

**Direct download (raw CSV):**
```
https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv
```

```bash
curl -o sample_data/boston_housing.csv \
  https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv
python app.py analyze sample_data/boston_housing.csv
```

> [!NOTE]
> The Boston Housing dataset has a documented ethical concern regarding the `B` column.
> It is included here solely as a numerical benchmark. Treat model outputs critically.

---

### 3. Online Retail — Time Series, High Cardinality

**Why it's great for this tool:** ~540 000 rows of UK e-commerce transactions with a
`InvoiceDate` datetime column, a high-cardinality `Description` column (>4 000 unique
product names), and a `CustomerID` column with ~25% nulls. Exercises the time-pattern
detector, the text-role inference, and the id-like / null-warning pipeline.

**What to expect:**
- `InvoiceDate` → time patterns detected, monthly trend reported
- `Description` → inferred as `text` role
- `CustomerID` → high-null warning + id_like flag
- `StockCode` → high-cardinality categorical warning
- Problem type hinted as `time_series`

**Direct download (raw CSV — UTF-8 encoded export):**
```
https://raw.githubusercontent.com/rajeevratan84/datascienceforbusiness/master/Online%20Retail.csv
```

```bash
curl -L -o sample_data/online_retail.csv \
  "https://raw.githubusercontent.com/rajeevratan84/datascienceforbusiness/master/Online%20Retail.csv"
python app.py analyze sample_data/online_retail.csv --output-dir ./outputs/retail
```

> [!TIP]
> The Online Retail file is large (~45 MB). Pass `--no-llm` for a fast first run, then
> re-run without it once you've confirmed the pipeline completes cleanly.

---

## Quick Download Script

Download all three at once:

```bash
curl -o sample_data/titanic.csv \
  https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

curl -o sample_data/boston_housing.csv \
  https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv

curl -L -o sample_data/online_retail.csv \
  "https://raw.githubusercontent.com/rajeevratan84/datascienceforbusiness/master/Online%20Retail.csv"
```

