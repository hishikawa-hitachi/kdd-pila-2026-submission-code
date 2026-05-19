#!/bin/bash

PATH_TO_LANCE_DATA=$1

if [ -z "$PATH_TO_LANCE_DATA" ]; then
    echo "Error: Path to Lance data is required."
    echo "Usage: $0 <path_to_lance_data>"
    echo "Example: $0 vector_db/test_db"
    exit 1
fi

chmod -R o+rx "$PATH_TO_LANCE_DATA"

FULL_PATH=$(realpath "$PATH_TO_LANCE_DATA")

docker run --rm \
  -p 8080:8080 \
  -v "$FULL_PATH":/data:ro \
  ghcr.io/gordonmurray/lance-data-viewer:lancedb-0.24.3