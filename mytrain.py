from ultralytics import YOLO
if __name__ == "__main__":
    model=YOLO(r"yolo11s.pt")
    model.train(
        data=r"D:\git\ultralytics-8.3.163\ultralytics\cfg\datasets\xz_dataset.yaml",#训练“***”数据集
        epochs=100,#训练轮数
        imgsz=640,#image size，如数据集图片尺寸较大，目标较小则把image size 调大，反之调小
        batch=-1,#=-1，自动调成最优打包数
        cache="ram",#=“ram"缓存
        workers=0,#工作者

    )