"""Check CUDA kernels and run one YOLO inference per model, without ROS."""
import os
import sys
import tempfile
from pathlib import Path


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else '0'
    files = Path(__file__).resolve().parent.parent / 'assets' / 'models'
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(YOLO_CONFIG_DIR=folder, YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', MPLBACKEND='Agg')
        import torch
        import torchvision
        import numpy as np
        from ultralytics import YOLO
        target = 'cpu' if device == 'cpu' else 'cuda:' + device
        if target != 'cpu':
            print('GPU', torch.cuda.get_device_name(int(device)))
        boxes = torch.tensor([[0., 0., 1., 1.]], device=target)
        torchvision.ops.nms(boxes, torch.ones(1, device=target), .5)
        for name in ('traffic_light', 'person', 'yolo11n', 'mission_objects'):
            model = YOLO(str(files / (name + '.pt')))
            model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, device=device, verbose=False)
            print(name, target, 'OK')


if __name__ == '__main__':
    main()
