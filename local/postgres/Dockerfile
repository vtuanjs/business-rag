FROM postgres:18
RUN apt-get update \
    && apt-get install -y postgresql-18-partman postgresql-18-pgvector \
    && rm -rf /var/lib/apt/lists/*
