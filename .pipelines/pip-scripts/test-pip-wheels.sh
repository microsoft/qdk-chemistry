#!/bin/bash
set -exo pipefail
PYTHON_VERSION=${1:-3.11}
MAC_BUILD=${2:-OFF}
export MAC_BUILD

PYTHON_TEST_WORKERS=${PYTHON_TEST_WORKERS:-1}
if ! [[ "$PYTHON_TEST_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: PYTHON_TEST_WORKERS must be a positive integer." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -d "/workspace/qdk-chemistry/python" ]; then
    PYTHON_DIR="/workspace/qdk-chemistry/python"
else
    PYTHON_DIR="$REPO_ROOT/python"
fi

EXACHEM_INSTALL_DIR="/workspace/exachem_install"
EXACHEM_REQUIRED="${EXACHEM_REQUIRED:-false}"
if [ -f "${EXACHEM_INSTALL_DIR}/bin/ExaChem" ]; then
    # ADO pipeline artifact ZIPs don't retain the executable bit.
    chmod +x "${EXACHEM_INSTALL_DIR}/bin/ExaChem"
fi

case "$EXACHEM_REQUIRED" in
    [Tt][Rr][Uu][Ee])
        if [ ! -x "${EXACHEM_INSTALL_DIR}/bin/ExaChem" ] || [ ! -d "${EXACHEM_INSTALL_DIR}/basis" ]; then
            echo "ERROR: ExaChem is required, but ${EXACHEM_INSTALL_DIR} is missing or incomplete." >&2
            exit 1
        fi
        ;;
esac

export DEBIAN_FRONTEND=noninteractive

if [ "$MAC_BUILD" == "OFF" ]; then
    # CFSClean3: redirect Ubuntu apt endpoints to the Azure-internal mirror.
    # Note: azure.archive.ubuntu.com only carries amd64/i386. Non-x86 architectures
    # (e.g. arm64) live under ubuntu-ports and must go to azure.ports.ubuntu.com,
    # otherwise apt gets a 404 for binary-<arch>/Packages and exits with code 100.
    _cfs_apt_redirect() {
        sed -i \
            -e 's|https\?://archive.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' \
            -e 's|https\?://security.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' \
            -e 's|https\?://ports.ubuntu.com/ubuntu-ports|http://azure.ports.ubuntu.com/ubuntu-ports|g' \
            "$1"
    }
    [ -f /etc/apt/sources.list.d/ubuntu.sources ] && _cfs_apt_redirect /etc/apt/sources.list.d/ubuntu.sources
    [ -f /etc/apt/sources.list ]                  && _cfs_apt_redirect /etc/apt/sources.list

    # Try to prevent stochastic segfault from libc-bin
    echo "Reinstalling libc-bin..."
    rm /var/lib/dpkg/info/libc-bin.*
    apt-get clean
    apt-get update -q
    apt-get install -y -q libc-bin

    # Update and install dependencies needed for testing
    echo "Installing apt dependencies..."
    apt-get update -q
    apt-get install -y -q \
        build-essential \
        curl \
        git \
        libbz2-dev \
        libffi-dev \
        liblzma-dev \
        libncursesw5-dev \
        libreadline-dev \
        libsqlite3-dev \
        libssl-dev \
        libxml2-dev \
        libxmlsec1-dev \
        make \
        python3 \
        python3-pip \
        python3-venv \
        tk-dev \
        unzip \
        wget \
        xz-utils \
        zlib1g-dev

    # ExaChem runs as a separate process in a fresh container, so install its runtime dependencies here.
    if [ -d "$EXACHEM_INSTALL_DIR" ]; then
        echo "Installing ExaChem runtime apt dependencies..."
        apt-get install -y -q \
            gfortran \
            libhdf5-dev \
            libnuma-dev \
            openmpi-bin \
            libopenmpi-dev
    fi

elif [ "$MAC_BUILD" == "ON" ]; then
    arch -arm64 brew update
    arch -arm64 brew upgrade
    arch -arm64 brew install \
        curl \
        ncurses \
        python \
        unzip \
        wget
    # Make sure Homebrew's python3 is preferred when bootstrapping conda.
    export PATH="/opt/homebrew/bin:$PATH"
fi

# Bootstrap Anaconda's `conda` and create the test env. See header of the
# sourced script for full rationale (CFSClean / ms-ensureconda platform gaps /
# Azure Artifacts feed auth).
# shellcheck disable=SC1091
. "$SCRIPT_DIR/bootstrap-conda.sh" testenv
conda activate testenv

python3 --version

python3 -m pip install --upgrade pip

# Install the wheel in the clean environment
cd "$PYTHON_DIR"

# Install built wheel with test dependencies
WHEEL=(repaired_wheelhouse/qdk_chemistry*.whl)
if [ ${#WHEEL[@]} -ne 1 ] || [ ! -f "${WHEEL[0]}" ]; then
    echo "ERROR: Expected exactly 1 wheel, found ${#WHEEL[@]}: ${WHEEL[*]}"
    exit 1
fi
python3 -m pip install "${WHEEL[0]}[test]"

# Snapshot the full env and feed it to a dry-run `pip install --report` so
# Component Governance's PipReportDetector sees every package in testenv.
# The report is auto-discovered when it sits next to a setup.py or
# requirements.txt in a non-hidden directory (the detector skips dotdirs
# like .pipelines/). The locally-built qdk_chemistry wheel is excluded
# because it is not resolvable from any index. See:
#   https://github.com/microsoft/component-detection/blob/main/docs/detectors/pip.md
#   https://github.com/microsoft/component-detection/issues/243
TEST_MANIFEST_DIR="$PYTHON_DIR/build/test-manifest/python$PYTHON_VERSION"
mkdir -p "$TEST_MANIFEST_DIR"
echo "------------------ Installed Python packages (testenv) ------------------"
python3 -m pip list --format=freeze --exclude qdk_chemistry \
    | tee "$TEST_MANIFEST_DIR/requirements.txt"
echo "-------------------------------------------------------------------------"
python3 -m pip install --dry-run --ignore-installed --quiet \
    --report "$TEST_MANIFEST_DIR/component-detection-pip-report.json" \
    -r "$TEST_MANIFEST_DIR/requirements.txt"

# Disable telemetry during testing
export QSHARP_PYTHON_TELEMETRY=false

# ExaChem/TAMM is optional: only present for the Linux x86_64 leg (built separately, downloaded as an artifact).
if [ -d "$EXACHEM_INSTALL_DIR" ]; then

    # Libint reads basis files from $LIBINT_DATA_PATH/basis.
    export LIBINT_DATA_PATH="${EXACHEM_INSTALL_DIR}"
    # Scoped to just this pytest invocation, for the ExaChem CCSD integration test's shutil.which("ExaChem") lookup.
    export PATH="${EXACHEM_INSTALL_DIR}/bin:${PATH}"
    # ${LD_LIBRARY_PATH:+...} avoids a trailing/empty ":" component when unset -- the dynamic loader treats
    # that as the current working directory, an untrusted-search-path risk.
    export LD_LIBRARY_PATH="${EXACHEM_INSTALL_DIR}/lib:${EXACHEM_INSTALL_DIR}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    # command -v confirms the binary is actually reachable on PATH.
    command -v ExaChem
    # The test container runs as root; OpenMPI's mpirun refuses to launch as root without these.
    export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
fi


# Run pytest suite
echo '=== Running pytest suite ==='
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
PYTHON_TEST_WORKERS=$(python3 -c "import os; print(min(int('$PYTHON_TEST_WORKERS'), os.cpu_count() or 1))")
echo "Pytest workers: $PYTHON_TEST_WORKERS; native thread limits: 1"
python3 -c "import numpy; import scipy.linalg; import qdk_chemistry; numpy.show_runtime()"

XDIST_ARGS=()
if [ "$PYTHON_TEST_WORKERS" -gt 1 ]; then
    XDIST_ARGS=(-n "$PYTHON_TEST_WORKERS" --dist=worksteal)
fi
mkdir -p "$PYTHON_DIR/test-results"
python3 -m pytest "${XDIST_ARGS[@]}" --junitxml="$PYTHON_DIR/test-results/pytest_report.xml" -v ./tests
