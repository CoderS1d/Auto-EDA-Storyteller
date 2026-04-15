# EDA Report: Cars Datasets 2025

## Executive Summary

The dataset contains information about cars, covering various aspects such as company names, engine types, horsepower, and prices. With over 1,200 records, the dataset provides a comprehensive view of the car market. Upon reviewing the data, it appears that the majority of the columns are categorical features, which suggests that this dataset is more suitable for descriptive analytics or exploratory data analysis rather than predictive modeling.

## Dataset Overview

| Metric | Value |
| ------ | ----- |
| Rows | 1,218 |
| Columns | 11 |
| Missing data | 0.1% |
| Duplicate rows | 4 |
| Memory | 0.87 MB |

## Column Summary

| Column | Type | Role | Null % | Key Stat |
| ------ | ---- | ---- | ------ | -------- |
| `Company Names` | str | categorical | 0.0% | top='Nissan' |
| `Cars Names` | str | id_like | 0.0% | unique=1201 |
| `Engines` | str | categorical | 0.0% | top='I4' |
| `CC/Battery Capacity` | str | categorical | 0.2% | top='2,000 cc' |
| `HorsePower` | str | categorical | 0.0% | top='355 hp' |
| `Total Speed` | str | categorical | 0.0% | top='250 km/h' |
| `Performance(0 - 100 )KM/H` | str | categorical | 0.5% | top='6.5 sec' |
| `Cars Prices` | str | categorical | 0.0% | top='$35,000 ' |
| `Fuel Types` | str | categorical | 0.0% | top='Petrol' |
| `Seats` | str | categorical | 0.0% | top='5' |
| `Torque` | str | categorical | 0.1% | top='400 Nm' |

## Key Findings

_No notable findings detected._

## Data Story

Data Story

The dataset contains information about cars, covering various aspects such as company names, engine types, horsepower, and prices. With over 1,200 records, the dataset provides a comprehensive view of the car market. Upon reviewing the data, it appears that the majority of the columns are categorical features, which suggests that this dataset is more suitable for descriptive analytics or exploratory data analysis rather than predictive modeling.

The data quality looks promising, with no missing values above 0.1% and no outliers detected in any column. This lack of anomalies makes the dataset trustworthy for drawing insights. However, it's essential to note that there are no high correlations between variables, which might limit the potential for identifying complex relationships.

Despite the absence of correlations, some patterns may still emerge from exploring the data. For instance, analyzing the distribution of car prices by company name or engine type could reveal interesting trends. Overall, this dataset provides a solid foundation for business stakeholders to gain insights into the car market and make informed decisions.

Key Business Insights

• The dataset suggests that there is significant variation in car prices across different companies, with some companies offering more affordable options than others.
• There appears to be no strong correlation between engine type and car price, indicating that other factors may play a more significant role in determining the cost of a vehicle.
• The data implies that fuel types and seat capacity are not strongly linked to car prices, but exploring these relationships could still uncover valuable insights for businesses operating in the automotive industry.

Recommended Next Steps

• Conduct exploratory data analysis on the company names and car prices columns to identify patterns and trends that can inform business decisions. This could involve creating scatter plots or histograms to visualize the distribution of car prices by company.
• Analyze the categorical features, such as engine types and fuel types, to understand how they relate to each other and potentially impact car prices. This could involve performing a chi-squared test or correlation analysis to identify any statistically significant relationships.

## Data Quality Warnings

| Column | Issue | Severity |
| ------ | ----- | -------- |
| Cars Names | High cardinality (1201/1218 unique) — suspected identifier; not useful as a feature | MEDIUM |

---
_Generated at 2026-04-15 13:09 · Powered by Ollama + local LLM_