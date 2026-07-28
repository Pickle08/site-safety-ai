from roboflow import Roboflow

rf = Roboflow(api_key="XJPhQJbMOVXnJXUCRzly")
project = rf.workspace("roboflow-universe-projects").project("construction-site-safety")
version = project.version(27)
dataset = version.download("yolov8", location="../dataset")

print("Dataset selesai didownload ke:", dataset.location)