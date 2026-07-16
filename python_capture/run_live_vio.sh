#!/usr/bin/env bash
# Wrapper for nori_live_vio.py -- must run with conda's libssl/libcrypto
# ahead of the system ones on LD_LIBRARY_PATH (see nori_live_vio.py's
# docstring for why: importing orbslam3_python fails otherwise with an
# OPENSSL_3.3.0 symbol-version error, and it has to be set before the
# process starts).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="/home/ubuntu/miniconda3/lib:${LD_LIBRARY_PATH}"
exec python3 "${SCRIPT_DIR}/nori_live_vio.py" "$@"
