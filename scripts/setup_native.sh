#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

UNAME_S="$(uname -s)"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
UV_BIN="${UV:-uv}"
if [[ "${UV_BIN}" != /* ]]; then
    UV_BIN="$(command -v "${UV_BIN}" 2>/dev/null || echo "${HOME}/.local/bin/uv")"
fi

need_cmd() {
    command -v "$1" >/dev/null 2>&1
}

install_linux_packages() {
    local missing=()
    need_cmd g++ || missing+=(g++)
    need_cmd make || missing+=(make)
    need_cmd tmux || missing+=(tmux)
    if ((${#missing[@]} == 0)) && need_cmd nvcc; then
        return
    fi
    if ! need_cmd apt-get; then
        echo "missing native tools: ${missing[*]:-nvcc}" >&2
        exit 1
    fi
    echo "Installing C++20 / CUDA host packages..."
    if [[ ${EUID:-$(id -u)} -eq 0 ]]; then
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential g++ make tmux nvidia-cuda-toolkit
    else
        sudo apt-get update
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential g++ make tmux nvidia-cuda-toolkit
    fi
}

find_nvcc() {
    if need_cmd nvcc; then
        command -v nvcc
        return
    fi
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        echo /usr/local/cuda/bin/nvcc
        return
    fi
    return 1
}

echo "=== Native C++20 / CUDA setup (${UNAME_S}) ==="

if [[ "${UNAME_S}" == "Linux" ]]; then
    install_linux_packages
    CXX="${CXX:-g++}"
elif [[ "${UNAME_S}" == "Darwin" ]]; then
    CXX="${CXX:-clang++}"
else
    echo "unsupported OS: ${UNAME_S}" >&2
    exit 1
fi

need_cmd "${CXX}" || { echo "missing C++ compiler: ${CXX}" >&2; exit 1; }
need_cmd make || { echo "missing make" >&2; exit 1; }

TMPDIR_NATIVE="$(mktemp -d "${TMPDIR:-/tmp}/axion-native-XXXXXX")"
trap 'rm -rf "${TMPDIR_NATIVE}"' EXIT

cat > "${TMPDIR_NATIVE}/cxx20.cpp" <<'EOF'
#include <concepts>
#include <span>
int main() { return 0; }
EOF
"${CXX}" -std=c++20 -O2 "${TMPDIR_NATIVE}/cxx20.cpp" -o "${TMPDIR_NATIVE}/cxx20"
"${TMPDIR_NATIVE}/cxx20"
echo "C++20 compiler: $("${CXX}" --version | head -n 1)"

if [[ "${UNAME_S}" == "Linux" ]]; then
    NVCC="$(find_nvcc)" || {
        echo "nvcc not found. Install the CUDA toolkit, then rerun make install." >&2
        exit 127
    }
    cat > "${TMPDIR_NATIVE}/cuda20.cu" <<'EOF'
__global__ void ping() {}
int main() {
    ping<<<1, 1>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
EOF
    "${NVCC}" -std=c++20 -arch=sm_86 "${TMPDIR_NATIVE}/cuda20.cu" -o "${TMPDIR_NATIVE}/cuda20"
    "${TMPDIR_NATIVE}/cuda20"
    echo "CUDA compiler: $("${NVCC}" --version | tail -n 1)"
fi

mkdir -p data output/runs output/relics output/reports output/cuda/build output/cuda/runs output/cuda/reports
make -C cuda all
make -C cuda check-host

if [[ -x "${UV_BIN}" ]]; then
    "${UV_BIN}" run --python "${PYTHON_VERSION}" python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
else:
    raise SystemExit("PyTorch cannot see a CUDA device")
PY
fi

echo "Native C++20 / CUDA environment is ready."
