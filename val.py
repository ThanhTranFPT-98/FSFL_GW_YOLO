import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'/notebooks/FSFL_GW_yolo/runs_train_stone/exp/weights/best.pt')
    model.val(data='/notebooks/FSFL_GW_yolo/data_stone.yaml',
              split='val',
              imgsz=640,
              batch=16,
              # rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name='exp',
              )