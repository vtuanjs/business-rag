"""`just canary-check` entry point — a manual one-off trigger for the canary
health check (`experiments.canary.evaluate_canaries`), the same function
the embedded Hatchet worker's cron runs every 15 minutes. Needs Postgres.
"""

import asyncio
import logging

from experiments.canary import evaluate_canaries


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    summaries = asyncio.run(evaluate_canaries())
    print(f"canary verdicts: {summaries}")


if __name__ == "__main__":
    main()
