"""`just drift` entry point — a manual one-off trigger for
`observability.scheduler.run_drift_if_due`, same relationship
`observability.daily_stats_cli` has to `just daily-stats`. A separate module
(not a `__main__` in `drift.py`) because `run_drift_if_due` lives in
`observability.scheduler`, which imports `drift` — putting the CLI there
avoids a cycle.
"""

import asyncio
import logging

from observability.scheduler import run_drift_if_due


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ran = asyncio.run(run_drift_if_due())
    print(f"drift detection ran: {ran}")


if __name__ == "__main__":
    main()
