"""Read-only smoke test of installed assets and ROS imports. Publishes no commands."""
import sys
import importlib
import numpy as np

from assets import verify
from paths import SHARE, PLAN
from course_driver import lap_stages
from road_localizer import VisualMap
from patrol_console import Console
from signal_watch import Reference


def main():
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Use system Python 3.10 in ROS Humble')
    for module in ('patrol_depth', 'patrol_history', 'live_camera', 'obstacle_map',
                   'person_watch', 'cone_watch', 'signal_stop', 'live_telemetry',
                   'pedestrian_yield', 'restart_check', 'patrol_siren', 'school_zone',
                   'nav_msgs.msg', 'sensor_msgs.msg', 'visualization_msgs.msg'):
        importlib.import_module(module)
    assets = list(verify(SHARE/'assets'))
    route = np.load(PLAN/'drive.npy', allow_pickle=False)
    stages = lap_stages(PLAN, route)
    signals = Reference(PLAN)
    if not stages or len(signals.route) != len(route):
        raise RuntimeError('Route and signal calibration mismatch')
    visual = VisualMap(PLAN/'reference.npz')
    for i in [0, len(visual.v)//2, len(visual.v)-1]:
        image, points, xyz = visual.reference(i)
        if image.shape != (480, 640) or not np.isfinite(xyz).all():
            raise RuntimeError(f'Invalid reference image {i}')
    if not Console(PLAN).road:
        raise RuntimeError('Map rendering failed')
    print(f'OK: {len(assets)} verified assets, {len(stages)} stages, {len(visual.v)} reference views')


if __name__ == '__main__':
    main()
