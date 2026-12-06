#!/usr/bin/env bash
# Build the Lambda layer with the same scikit-learn version used for training (Linux x86_64, Python 3.12;
# the python3.12 runtime runs on Amazon Linux 2023, glibc 2.34, so manylinux_2_28 wheels load).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf build/layer && mkdir -p build/layer/python
pip install --quiet --target build/layer/python --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --implementation cp \
  --python-version 3.12 --only-binary=:all: -r deploy/layer-requirements.txt
cd build/layer/python
# Trim files the runtime never loads, to stay under Lambda's 250 MB unzipped limit
find . -type d \( -name tests -o -name __pycache__ \) -prune -exec rm -rf {} +
rm -rf boto3 botocore s3transfer
cd ..
du -sh python
rm -f ../sklearn_layer.zip && zip -q -r9 ../sklearn_layer.zip python
ls -lh ../sklearn_layer.zip
