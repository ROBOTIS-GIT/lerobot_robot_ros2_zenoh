#!/usr/bin/env bash

set -euo pipefail

pgrep -f '[k]1-decoupled-wbc' >/dev/null
test -f "${K1_WBC_MODEL:-/models/policy.pt}"
test -r "${K1_WBC_MODEL:-/models/policy.pt}"
