import os
from pathlib import Path
import shutil
import tempfile

import open3d as o3d


def read_point_cloud(filename):
    """Read Unicode paths with Windows Open3D builds that use narrow file APIs."""
    path = Path(filename)
    if os.name != "nt" or str(path).isascii() or not path.is_file():
        return o3d.io.read_point_cloud(str(path))

    # A relative name is ASCII even if the current working directory is Unicode.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        alias = Path(tmp) / ("cloud" + path.suffix)
        try:
            os.link(path, alias)
        except OSError:  # Hard links require both paths to be on the same volume.
            shutil.copyfile(path, alias)
        return o3d.io.read_point_cloud(os.path.relpath(alias))


def find_ply_files(root_dir):
    """在根目录中递归搜索所有的 .ply 文件。"""
    ply_files = []
    print(f"正在根目录 '{root_dir}' 中搜索 .ply 文件...")
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(".ply"):
                ply_files.append(os.path.join(dirpath, f))
    ply_files.sort()
    return ply_files

def find_png_in_same_dir(ply_path):
    """在给定的.ply文件所在的目录中，查找第一个.png文件。"""
    directory = os.path.dirname(ply_path)
    for filename in os.listdir(directory):
        if filename.lower().endswith('.png'):
            return os.path.join(directory, filename)
    return None