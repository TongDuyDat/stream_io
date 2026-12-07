#!/usr/bin/env bash
# Explicit native runtime setup; importing the Python package never installs anything.
set -euo pipefail

python=${STREAM_IO_PYTHON:-python}

fail() { printf '%s\n' "$*" >&2; exit 1; }

check() {
    case "$1" in
        ffmpeg)
            ffmpeg -version >/dev/null 2>&1 && ffprobe -version >/dev/null 2>&1
            ;;
        gstreamer|deepstream)
            gst-inspect-1.0 --version >/dev/null 2>&1 || return 1
            "$python" - "$1" <<'PY'
import sys

try:
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstVideo", "1.0")
    from gi.repository import Gst, GstVideo
    Gst.init(None)
    elements = ["uridecodebin", "appsrc", "appsink", "rtspsrc", "h264parse", "h265parse", "qtdemux"]
    if sys.argv[1] == "deepstream":
        elements += ["nvv4l2decoder", "nvvideoconvert"]
        from pyds import get_nvds_buf_surface_gpu
        if not callable(get_nvds_buf_surface_gpu):
            raise RuntimeError("missing pyds NVMM API")
    missing = [name for name in elements if Gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError("missing GStreamer elements: " + ", ".join(missing))
    print(Gst.version_string())
except (ImportError, OSError, ValueError, RuntimeError) as exc:
    sys.exit(str(exc))
PY
            ;;
    esac
}

apt_install() {
    command -v apt-get >/dev/null || fail 'Cần Debian/Ubuntu có APT.'
    local -a apt=(apt-get)
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || fail 'Cần quyền root hoặc sudo để cài gói APT.'
        apt=(sudo apt-get)
    fi
    "${apt[@]}" update
    "${apt[@]}" install -y --no-install-recommends --no-remove "$@"
}

installed() {
    [[ $(dpkg-query -W -f='${db:Status-Status}' "$1" 2>/dev/null) == installed ]]
}

download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 2 --connect-timeout 15 --output "$3" "$1"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check --status || fail "SHA-256 không khớp: ${3##*/}"
}

install_deepstream() (
    [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'DeepStream 6.4 cần Linux x86_64/dGPU.'
    [[ $(uname -r | tr '[:upper:]' '[:lower:]') != *microsoft* ]] ||
        fail 'Không cài DeepStream 6.4 trên WSL2; dùng FFmpeg/NVDEC hoặc chạy trên Ubuntu 22.04/dGPU.'
    . /etc/os-release
    [[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 22.04 ]] || fail 'Gói DeepStream 6.4 này cần Ubuntu 22.04.'
    "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))' || fail 'DeepStream 6.4/pyds cần Python 3.10.'
    [[ $("$python" -c 'import sys; print(sys.base_prefix)') == /usr ]] ||
        fail 'Dùng Python 3.10 của Ubuntu hoặc venv --system-site-packages để cài SDK native.'
    "$python" -m pip --version >/dev/null || fail 'Cần pip trong Python chạy capture để cài pyds.'
    "$BASH" "${BASH_SOURCE[0]}" install gstreamer

    if installed deepstream-6.4 && "$python" -c 'from pyds import get_nvds_buf_surface_gpu' 2>/dev/null; then
        return 0
    fi
    command -v curl >/dev/null || apt_install ca-certificates curl
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT

    if ! installed deepstream-6.4; then
        sdk=deepstream-6.4_6.4.0-1_amd64.deb
        download "https://api.ngc.nvidia.com/v2/resources/nvidia/deepstream/versions/6.4/files/$sdk" \
            fb02e609b256c677847a442193465a0f7e2b0d9ce7e2b9bbb5757a40334c85ac "$work/$sdk"
        if ! installed cuda-keyring; then
            keyring=cuda-keyring_1.1-1_all.deb
            download "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/$keyring" \
                d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df "$work/$keyring"
            apt_install "$work/$keyring"
        fi
        trt='8.6.1.6-1+cuda12.0'
        apt_install "$work/$sdk" libpython3.10 libgstrtspserver-1.0-0 libjansson4 librdkafka1 \
            libcublas-12-2 libcublas-dev-12-2 \
            libcudnn8=8.9.4.25-1+cuda12.2 libcudnn8-dev=8.9.4.25-1+cuda12.2 \
            "libnvinfer8=$trt" "libnvinfer-dev=$trt" "libnvinfer-plugin8=$trt" "libnvinfer-plugin-dev=$trt" \
            "libnvparsers8=$trt" "libnvparsers-dev=$trt" "libnvonnxparsers8=$trt" "libnvonnxparsers-dev=$trt"
    fi
    if ! "$python" -c 'from pyds import get_nvds_buf_surface_gpu' 2>/dev/null; then
        wheel=pyds-1.1.10-py3-none-linux_x86_64.whl
        download "https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.1.10/$wheel" \
            313a0067d9bc325fc581ac86dd52e3be3d5a3264d7b6aa7535c8f299944388cc "$work/$wheel"
        "$python" -m pip install --no-deps --force-reinstall "$work/$wheel"
    fi
)

[[ $# == 2 && ( $1 == check || $1 == install ) && ( $2 == ffmpeg || $2 == gstreamer || $2 == deepstream ) ]] ||
    fail 'Dùng: bash setup_runtime.sh {check|install} {ffmpeg|gstreamer|deepstream}'
action=$1
runtime=$2
if check "$runtime"; then
    printf '%s\n' "$runtime: đã sẵn sàng, không cài lại."
    exit 0
fi
[[ $action == install ]] || fail "$runtime: runtime chưa sẵn sàng trong môi trường hiện tại."

case "$runtime" in
    ffmpeg)
        apt_install ffmpeg
        ;;
    gstreamer)
        prefix=$("$python" -c 'import sys; print(sys.prefix)')
        if [[ -d "$prefix/conda-meta" ]]; then
            # APT's Python bindings are not installed into a conda interpreter.
            for manager in micromamba mamba conda; do
                if command -v "$manager" >/dev/null; then
                    "$manager" install -y -p "$prefix" -c conda-forge --freeze-installed \
                        pygobject gstreamer gst-python gst-plugins-base gst-plugins-good gst-plugins-bad
                    break
                fi
            done
            command -v "$manager" >/dev/null || fail 'Không thấy micromamba/mamba/conda; mở shell có trình quản lý env rồi chạy lại.'
        elif [[ $("$python" -c 'import sys; print(sys.base_prefix)') == /usr ]]; then
            apt_install python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0 \
                gir1.2-gst-plugins-base-1.0 gstreamer1.0-tools gstreamer1.0-plugins-base \
                gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
        else
            fail 'Dùng Python hệ thống, venv có --system-site-packages hoặc môi trường conda cho GStreamer.'
        fi
        ;;
    deepstream)
        install_deepstream
        ;;
esac
check "$runtime" || fail "$runtime: đã thử cài, nhưng runtime vẫn chưa dùng được trong môi trường hiện tại."
printf '%s\n' "$runtime: đã sẵn sàng."
