#### Headless, CPU-only replication image for ForceCapture (ForceMimic, ICRA 2025).
####
#### ForceCapture is the data pipeline of a hand-held force-motion capture system
#### (2x RealSense T265, RealSense L515, ATI/Flexiv F/T sensor, PDCD angle encoder).
#### Recording (collect_data.py, live tare_pyft.py) needs that hardware; everything after
#### the recording runs here: F/T tare from a pose/force log, recording -> per-stage HDF5
#### (create_hdf5.py), merge + delta filter + obs/action windows (merge_hdf5.py), the
#### playback of visualize_merge.py (open3d window inside Xvfb) and the authors' cvt_robomimic.py converter.
####
#### Build (from the repository root; r3kit is cloned at the submodule commit, so the
#### git@ submodule URL does not need to be initialised):
####   docker build -t osrr/forcemimic__forcecapture:demo .
####
#### Run the demo (prints "[demo] RESULT: PASS|FAIL", exit code 0|1):
####   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_forcecapture \
####     osrr/forcemimic__forcecapture:demo
#### Part 1 is a synthetic recording with known ground truth pushed through the real
#### pipeline (tare_pyft.py offline branch, create_hdf5.py, merge_hdf5.py). Part 2 reads the
#### authors' released zucchini_shave.hdf5 (9.65 GB, Google Drive) by HTTP range requests,
#### copies a few demos to a small local file (~100s of MB transferred) and runs
#### visualize_merge.py (playback in Xvfb) and cvt_robomimic.py on it (~9 min in total).
#### Options (environment variables, see docker/run_demo.py):
####   -e DEMO_REAL=0                   skip part 2 (offline)
####   -e DEMO_REAL_DEMOS=2             number of released demos to copy
####   -e DEMO_REAL_HDF5=/data/zucchini_shave.hdf5  use a local copy (with -v <data>:/data)
####   -e DEMO_OUT=/out                 keep outputs (with -v <dir>:/out), default: tempdir
####
#### Interactive GUIs (visualize_*.py, open3d + pynput) need an X server:
####   docker run --rm -it -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
####     -v <data>:/data osrr/forcemimic__forcecapture:demo bash
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MAKEFLAGS=-j3

# open3d / opencv runtime libraries, Xvfb for pynput (it needs an X server at import time)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates libgl1 libglib2.0-0 libgomp1 libx11-6 libxext6 libxrender1 \
        libxi6 libxtst6 libxkbcommon0 libusb-1.0-0 xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

# r3kit at the commit pinned by the forcecapture submodule (4ad621a); its setup.py deps
RUN pip install "numpy<2" "opencv-python-headless==4.10.0.84" "open3d==0.18.0" \
        matplotlib scipy transformations "pyrealsense2==2.53.1.4623" pyserial \
        h5py configargparse tqdm fsspec aiohttp requests
# pynput pulls evdev, which has no wheel and is compiled here (build tools removed after)
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev linux-libc-dev \
    && pip install "pynput==1.8.1" \
    && apt-get purge -y gcc libc6-dev linux-libc-dev && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*
ARG R3KIT_COMMIT=4ad621a0c0232c5175e3a6dc65c200714f39b954
RUN git clone https://github.com/ForceMimic/r3kit.git /opt/r3kit \
    && git -C /opt/r3kit checkout ${R3KIT_COMMIT} \
    && pip install --no-deps -e /opt/r3kit

COPY . /opt/forcecapture
WORKDIR /opt/forcecapture

RUN useradd -m -u 1000 focap
USER focap
CMD ["python", "docker/run_demo.py"]
