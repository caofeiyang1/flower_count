from ultralytics import YOLO
if __name__ == "__main__":
    model=YOLO(r"yolo11n.pt")
    model.train(
        data=r"coco8.yaml",#训练“***”数据集
        epochs=30,#训练轮数
        imgsz=640,#image size
        batch=-1,#=-1，自动调成最优打包数
        cache="ram",#=“ram"缓存
        workers=0,#工作者
    )