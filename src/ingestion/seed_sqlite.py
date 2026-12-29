"""Seed the read-only SQLite database (`data/financials.db`) for Apple, Microsoft, and NVIDIA.

Financial figures are in millions of USD and reflect Form 10-K reported figures
for Fiscal Years 2023, 2024, and 2025 (with FY2022 baseline revenue used to
compute FY2023 YoY revenue growth accurately).
"""

from __future__ import annotations

from contextlib import closing
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from src.config import get_settings


@dataclass(frozen=True)
class CompanySeed:
    ticker: str
    company_name: str
    sector: str
    fiscal_year_end_month: str
    headquarters: str


@dataclass(frozen=True)
class AnnualMetricSeed:
    ticker: str
    company_name: str
    fiscal_year: int
    fiscal_period_end: str
    prior_year_revenue_usd_millions: float
    revenue_usd_millions: float
    gross_profit_usd_millions: float
    operating_income_usd_millions: float
    net_income_usd_millions: float
    rd_spend_usd_millions: float


COMPANIES: tuple[CompanySeed, ...] = (
    CompanySeed(
        ticker="AAPL",
        company_name="Apple",
        sector="Consumer Technology & Ecosystem",
        fiscal_year_end_month="September",
        headquarters="Cupertino, California",
    ),
    CompanySeed(
        ticker="MSFT",
        company_name="Microsoft",
        sector="Enterprise Cloud & Productivity Software",
        fiscal_year_end_month="June",
        headquarters="Redmond, Washington",
    ),
    CompanySeed(
        ticker="NVDA",
        company_name="NVIDIA",
        sector="Accelerated Computing & AI Semiconductors",
        fiscal_year_end_month="January",
        headquarters="Santa Clara, California",
    ),
)

ANNUAL_METRICS: tuple[AnnualMetricSeed, ...] = (
    # Apple Inc. (Fiscal Year ends late September)
    AnnualMetricSeed(
        ticker="AAPL",
        company_name="Apple",
        fiscal_year=2023,
        fiscal_period_end="2023-09-30",
        prior_year_revenue_usd_millions=394328.0,
        revenue_usd_millions=383285.0,
        gross_profit_usd_millions=169148.0,
        operating_income_usd_millions=114301.0,
        net_income_usd_millions=96995.0,
        rd_spend_usd_millions=29915.0,
    ),
    AnnualMetricSeed(
        ticker="AAPL",
        company_name="Apple",
        fiscal_year=2024,
        fiscal_period_end="2024-09-28",
        prior_year_revenue_usd_millions=383285.0,
        revenue_usd_millions=391035.0,
        gross_profit_usd_millions=180683.0,
        operating_income_usd_millions=123216.0,
        net_income_usd_millions=93736.0,
        rd_spend_usd_millions=31370.0,
    ),
    AnnualMetricSeed(
        ticker="AAPL",
        company_name="Apple",
        fiscal_year=2025,
        fiscal_period_end="2025-09-27",
        prior_year_revenue_usd_millions=391035.0,
        revenue_usd_millions=416161.0,
        gross_profit_usd_millions=195201.0,
        operating_income_usd_millions=133050.0,
        net_income_usd_millions=112010.0,
        rd_spend_usd_millions=34550.0,
    ),
    # Microsoft Corporation (Fiscal Year ends June 30)
    AnnualMetricSeed(
        ticker="MSFT",
        company_name="Microsoft",
        fiscal_year=2023,
        fiscal_period_end="2023-06-30",
        prior_year_revenue_usd_millions=198270.0,
        revenue_usd_millions=211915.0,
        gross_profit_usd_millions=146052.0,
        operating_income_usd_millions=88523.0,
        net_income_usd_millions=72361.0,
        rd_spend_usd_millions=27195.0,
    ),
    AnnualMetricSeed(
        ticker="MSFT",
        company_name="Microsoft",
        fiscal_year=2024,
        fiscal_period_end="2024-06-30",
        prior_year_revenue_usd_millions=211915.0,
        revenue_usd_millions=245122.0,
        gross_profit_usd_millions=171008.0,
        operating_income_usd_millions=109433.0,
        net_income_usd_millions=88136.0,
        rd_spend_usd_millions=29510.0,
    ),
    AnnualMetricSeed(
        ticker="MSFT",
        company_name="Microsoft",
        fiscal_year=2025,
        fiscal_period_end="2025-06-30",
        prior_year_revenue_usd_millions=245122.0,
        revenue_usd_millions=281724.0,
        gross_profit_usd_millions=193893.0,
        operating_income_usd_millions=128528.0,
        net_income_usd_millions=101832.0,
        rd_spend_usd_millions=32488.0,
    ),
    # NVIDIA Corporation (Fiscal Year ends late January)
    AnnualMetricSeed(
        ticker="NVDA",
        company_name="NVIDIA",
        fiscal_year=2023,
        fiscal_period_end="2023-01-29",
        prior_year_revenue_usd_millions=26914.0,
        revenue_usd_millions=26974.0,
        gross_profit_usd_millions=15356.0,
        operating_income_usd_millions=4224.0,
        net_income_usd_millions=4368.0,
        rd_spend_usd_millions=7339.0,
    ),
    AnnualMetricSeed(
        ticker="NVDA",
        company_name="NVIDIA",
        fiscal_year=2024,
        fiscal_period_end="2024-01-28",
        prior_year_revenue_usd_millions=26974.0,
        revenue_usd_millions=60922.0,
        gross_profit_usd_millions=44301.0,
        operating_income_usd_millions=32972.0,
        net_income_usd_millions=29760.0,
        rd_spend_usd_millions=8675.0,
    ),
    AnnualMetricSeed(
        ticker="NVDA",
        company_name="NVIDIA",
        fiscal_year=2025,
        fiscal_period_end="2025-01-26",
        prior_year_revenue_usd_millions=60922.0,
        revenue_usd_millions=130497.0,
        gross_profit_usd_millions=97858.0,
        operating_income_usd_millions=81453.0,
        net_income_usd_millions=72880.0,
        rd_spend_usd_millions=12914.0,
    ),
)

SCHEMA_SQL = """
DROP TABLE IF EXISTS financial_metrics;
DROP TABLE IF EXISTS companies;

CREATE TABLE companies (
    ticker TEXT PRIMARY KEY,
    company_name TEXT NOT NULL UNIQUE,
    sector TEXT NOT NULL,
    fiscal_year_end_month TEXT NOT NULL,
    headquarters TEXT NOT NULL
);

CREATE TABLE financial_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL REFERENCES companies(ticker),
    company_name TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    fiscal_period_end TEXT NOT NULL,
    revenue_usd_millions REAL NOT NULL,
    gross_profit_usd_millions REAL NOT NULL,
    gross_margin_pct REAL NOT NULL,
    operating_income_usd_millions REAL NOT NULL,
    operating_margin_pct REAL NOT NULL,
    net_income_usd_millions REAL NOT NULL,
    net_margin_pct REAL NOT NULL,
    rd_spend_usd_millions REAL NOT NULL,
    rd_pct_of_revenue REAL NOT NULL,
    revenue_yoy_growth_pct REAL NOT NULL,
    UNIQUE (ticker, fiscal_year)
);

CREATE INDEX idx_metrics_ticker_fy ON financial_metrics(ticker, fiscal_year);
CREATE INDEX idx_metrics_company_fy ON financial_metrics(company_name, fiscal_year);
"""


def compute_derived_row(m: AnnualMetricSeed) -> tuple:
    """Compute consistent margin, R&D intensity, and YoY growth percentages."""
    gross_margin_pct = round((m.gross_profit_usd_millions / m.revenue_usd_millions) * 100.0, 2)
    operating_margin_pct = round(
        (m.operating_income_usd_millions / m.revenue_usd_millions) * 100.0, 2
    )
    net_margin_pct = round((m.net_income_usd_millions / m.revenue_usd_millions) * 100.0, 2)
    rd_pct_of_revenue = round((m.rd_spend_usd_millions / m.revenue_usd_millions) * 100.0, 2)
    revenue_yoy_growth_pct = round(
        ((m.revenue_usd_millions - m.prior_year_revenue_usd_millions) / m.prior_year_revenue_usd_millions)
        * 100.0,
        2,
    )
    return (
        m.ticker,
        m.company_name,
        m.fiscal_year,
        m.fiscal_period_end,
        m.revenue_usd_millions,
        m.gross_profit_usd_millions,
        gross_margin_pct,
        m.operating_income_usd_millions,
        operating_margin_pct,
        m.net_income_usd_millions,
        net_margin_pct,
        m.rd_spend_usd_millions,
        rd_pct_of_revenue,
        revenue_yoy_growth_pct,
    )


def seed_database(db_path: Path) -> None:
    """Create and populate `financials.db` idempotently."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            """
            INSERT INTO companies (
                ticker, company_name, sector, fiscal_year_end_month, headquarters
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (c.ticker, c.company_name, c.sector, c.fiscal_year_end_month, c.headquarters)
                for c in COMPANIES
            ],
        )
        conn.executemany(
            """
            INSERT INTO financial_metrics (
                ticker,
                company_name,
                fiscal_year,
                fiscal_period_end,
                revenue_usd_millions,
                gross_profit_usd_millions,
                gross_margin_pct,
                operating_income_usd_millions,
                operating_margin_pct,
                net_income_usd_millions,
                net_margin_pct,
                rd_spend_usd_millions,
                rd_pct_of_revenue,
                revenue_yoy_growth_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [compute_derived_row(m) for m in ANNUAL_METRICS],
        )
        conn.commit()


def verify_read_only(ro_uri: str) -> None:
    """Open the seeded DB using `?mode=ro` and print summary metrics."""
    with closing(sqlite3.connect(ro_uri, uri=True)) as conn:
        rows = conn.execute(
            """
            SELECT ticker, fiscal_year, revenue_usd_millions, operating_margin_pct,
                   net_income_usd_millions, rd_spend_usd_millions, revenue_yoy_growth_pct
            FROM financial_metrics
            ORDER BY ticker, fiscal_year
            """
        ).fetchall()

    print(f"Verified {len(rows)} rows via read-only URI: {ro_uri}")
    print("Ticker | FY   | Revenue ($M) | Op Margin % | Net Income ($M) | R&D ($M) | YoY Growth %")
    print("-" * 86)
    for ticker, fy, rev, opm, ni, rd, yoy in rows:
        print(
            f"{ticker:<6} | {fy} | {rev:>12,.0f} | {opm:>10.2f}% | {ni:>15,.0f} | {rd:>8,.0f} | {yoy:>11.2f}%"
        )


if __name__ == "__main__":
    settings = get_settings()
    seed_database(settings.sqlite_db_path)
    verify_read_only(settings.sqlite_ro_uri)
