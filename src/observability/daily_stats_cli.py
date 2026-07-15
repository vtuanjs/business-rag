"""`just daily-stats` entry point — a manual one-off trigger for
`observability.scheduler.run_daily_stats_if_due`, same relationship
`observability.archive`'s own `main()` has to `just archive-traces`. A
separate module (rather than a `__main__` block in `daily_stats.py`) since
`run_daily_stats_if_due` lives in `observability.scheduler`, which already
imports `daily_stats` — putting the CLI there instead avoids a cycle.
"""

import asyncio
import logging

from observability.scheduler import run_daily_stats_if_due


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    computed = asyncio.run(run_daily_stats_if_due())
    print(f"computed daily stats for {len(computed)} day(s): {computed}")


if __name__ == "__main__":
    main()
