"""Use the installed ROS share tree for inputs and private user directories for output."""
import os
from pathlib import Path

if "PATROL_SHARE" in os.environ:
    SHARE = Path(os.environ["PATROL_SHARE"])
else:
    # Python resolves symlinks to the source tree under colcon --symlink-install.
    from ament_index_python.packages import get_package_share_directory
    SHARE = Path(get_package_share_directory("campus_patrol"))
PLAN = SHARE / "assets" / "map"
MODELS = SHARE / "assets" / "models"
ROOT = Path(os.getenv("PATROL_RESULTS", Path.home()/"campus_patrol_runs")).expanduser().resolve()
TRIAL = Path(os.getenv("PATROL_TRIAL", ROOT/"idle"))
RAM = Path(os.getenv("PATROL_RAM", ROOT/"idle"))
