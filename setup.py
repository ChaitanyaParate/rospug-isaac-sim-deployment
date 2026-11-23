from glob import glob
import os
from setuptools import find_packages, setup

package_name = "rospug_sim"

data_files = [
    ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
    (f"share/{package_name}", ["package.xml"]),
    (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    (f"share/{package_name}/config", glob("config/*.yaml") + glob("config/*.rviz")),
    (
        f"share/{package_name}/maps",
        glob("maps/*.yaml")
        + glob("maps/*.pgm")
        + glob("maps/*.png")
        + glob("maps/*.posegraph")
        + glob("maps/*.data"),
    ),
]

for dirpath, _, filenames in os.walk("policies"):
    files = [os.path.join(dirpath, fname) for fname in sorted(filenames) if not fname.startswith(".")]
    if files:
        data_files.append((os.path.join("share", package_name, dirpath), files))

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test", "scripts"]),
    data_files=data_files,
    install_requires=["setuptools", "numpy>=1.24", "PyYAML>=6.0"],
    zip_safe=True,
    maintainer="Chaitanya Parate",
    maintainer_email="paratechaitanya1@gmail.com",
    description="Hierarchical Stage 1 CPG-RL locomotion and Stage 2B LiDAR navigation deployment for ROSpug in Isaac Sim.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "locomotion_node = rospug_sim.locomotion_node:main",
            "navigation_node = rospug_sim.navigation_node:main",
            "visualize_lidar_rays = rospug_sim.visualize_lidar_rays:main",
        ],
    },
)

