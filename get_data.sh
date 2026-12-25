#!/bin/bash
# Official Task 1 files, downloaded from the organizers' release page (they are not redistributed here).
set -e
cd "$(dirname "$0")"; mkdir -p data/task1
B=https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download
curl -fL "$B/task1-training-v1/train.json" -o data/task1/train.json
curl -fL "$B/task1-phase2-v1/testp2.json" -o data/task1/testp2.json
echo "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139  data/task1/testp2.json" | sha256sum -c
