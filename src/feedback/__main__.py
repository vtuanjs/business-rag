"""`just harvest-feedback` entry point — a manual one-off trigger for the
training-data harvest (`feedback.tasks.harvest_all`), the same idempotent
function the Hatchet cron and the FastAPI startup catch-up call. Needs
Postgres.
"""

import asyncio
import logging

from feedback.tasks import harvest_all


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    counts = asyncio.run(harvest_all())
    print(f"harvested training examples: {counts}")


if __name__ == "__main__":
    main()
