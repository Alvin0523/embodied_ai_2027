"""Expose matching FFmpeg 7 libraries already shipped by local PyAV for torchcodec.

No binaries copied, no global environment or system changes. Use printed
LD_LIBRARY_PATH only in the NVIDIA Python processes.
"""
from pathlib import Path
from os.path import relpath

root = Path("out/recheck/g1-data/ffmpeg7")
source = Path(".train-env/lib/python3.12/site-packages/av.libs")
abis = {"avcodec": 61, "avutil": 59, "avdevice": 61, "avfilter": 10, "avformat": 61,
        "swscale": 8, "swresample": 5}
root.mkdir(exist_ok=True, parents=True)
for name, major in abis.items():
    src, = source.glob(f"lib{name}-*.so.{major}.*")
    dst = root / f"lib{name}.so.{major}"
    if not dst.is_symlink():
        dst.symlink_to(relpath(src, dst.parent))
    if not dst.samefile(src):
        raise ValueError(dst)
print(f'export LD_LIBRARY_PATH="{root.resolve()}:{source.resolve()}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"')
