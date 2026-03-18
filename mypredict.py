from sympy.printing.pretty.pretty_symbology import line_width

from ultralytics import YOLO
model = YOLO(r"D:\git\ultralytics-8.3.163\runs\detect\train3\weights\best.pt")#用yolo11n.pt这个模型预测
model.predict(
    source=r"D:\git\ultralytics-8.3.163\datasets\remaining_folder",#=要预测的图片的路径，source=0预测摄像头
    save=True,#是否保存预测结果
    show=False,#是否立刻显示结果
    save_txt=True,

)