"""Top-level alias for the clear-sky forecast revision ledger."""

from stargaze_camp_rank.batch_recommend.forecast_book import (
    ClearForecastBook,
    normalize_action,
    parse_forecast_revision,
    subtract_half_open_interval,
)

ForecastRevisionBook = ClearForecastBook

__all__ = [
    "ClearForecastBook",
    "ForecastRevisionBook",
    "parse_forecast_revision",
    "normalize_action",
    "subtract_half_open_interval",
]
