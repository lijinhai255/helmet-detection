# 安全视觉检测工作台

在浏览器里打开一张图片或一段视频，就能查看安全帽、火焰与烟雾的检测框，也可以看模型沿餐盘剩菜和酱汁画出的轮廓。点选右侧的目标可以高亮它，切换「显示标注」可以对照原图。

[在线体验 · 光盘识别](https://allstack.me/vision/?mode=plate) · [安全帽检测](https://allstack.me/vision/?mode=helmet) · [火焰与烟雾](https://allstack.me/vision/?mode=fire)

## 三个模式的实际画面

### 光盘识别

先选「贝壳意面」，绿色轮廓圈出了 1 块固体剩菜，橙色轮廓圈出了 2 块酱汁。右侧百分比是各区域的模型置信度。面积占比使用所有分割区域的并集，分母是整张照片。

![贝壳意面检测，绿色剩菜和橙色酱汁的分割轮廓及右侧计数](docs/screenshots/plate.png)

餐盘模型在 Apple M3 Pro 上用 3 张人工标注的照片微调了 240 轮，只有意面图含有酱汁标注。三个样例能看出它目前的能力边界。

| 样图 | 是否参与训练 | 实际结果 |
| --- | --- | --- |
| 贝壳意面 | 是 | 检出 1 块剩菜、2 块酱汁，与人工标注数量一致。 |
| 豆类剩菜 | 否，留作验证 | 人工标了 3 块，模型只报了 1 块剩菜，酱汁计数为 0。 |
| 红酱餐盘 | 否，额外实拍样图 | 圈出了左侧一小块酱汁，漏掉了盘底明显的红酱。此图只作目视比较。 |

### 安全帽检测

「设备间巡检」样图检出 1 个疑似未戴安全帽的目标。计数对应当前帧中的检测框，视频中的同一个人可以跨帧重复出现。

![设备间样图，框出疑似未戴安全帽的位置](docs/screenshots/helmet.png)

### 火焰与烟雾

「车辆起火」样图同时检出了火焰和烟雾。也可以点「现场视频」，播放或拖动到某一帧重新检测。这些结果供人工复核。

![车辆起火样图，分别框出火焰和烟雾](docs/screenshots/fire.png)

## 在自己的电脑上运行

先克隆仓库。仓库包含推理所需的三个 ONNX 权重和所有内置样图。

```sh
git clone https://github.com/lijinhai255/helmet-detection-demo.git
cd helmet-detection-demo
```

**使用 Docker。** 在仓库根目录运行以下命令，首次构建会下载依赖。CPU 即可完成推理。

```sh
docker build -t helmet-detection-demo .
docker run -d --name helmet-detection-demo --restart unless-stopped \
  -p 127.0.0.1:5186:5186 helmet-detection-demo
```

**使用源码。** 准备 Node.js 22.12+ 或 24、pnpm、uv 和 Python 3.12，然后执行以下命令。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r server/requirements.txt
pnpm install --frozen-lockfile
pnpm build
pnpm start
```

两种方式都可以打开[本地光盘识别](http://127.0.0.1:5186/?mode=plate)。开发 React 前端时，保持 Python 服务运行，另开终端运行 `pnpm dev`。Vite 会把检测请求代理给本机 Python 服务。

## 页面怎样运行模型

1. 浏览器读取图片，或从正在播放的视频截取当前帧，将 JPEG 发往同源的 `POST api/detect?mode=plate`。上传的视频在浏览器内播放。使用在线版时，待检测的图像帧会发送到服务器；使用本地版时，帧由本机服务处理。
2. Python 服务在内存中解码、等比缩放和补边，再用 OpenCV DNN 执行对应的 ONNX 网络。餐盘模式分别对两类做非极大值抑制并解码掩膜，返回归一化轮廓。安全帽与火烟模式返回归一化检测框。
3. React 在原图上叠加轮廓或边框，显示类别和分数。下列命令可以用同一张样图直接调用本地服务。

```sh
curl -fsS -H 'Content-Type: image/jpeg' \
  --data-binary @public/samples/plate-pasta.jpg \
  'http://127.0.0.1:5186/api/detect?mode=plate'
```

| 模式 | 输入尺寸 | 置信度阈值 | 返回的类别 |
| --- | --- | --- | --- |
| `helmet` | 640 × 640 | 0.25 | `hardhat`、`no-hardhat` |
| `fire` | 320 × 320 | 0.40 | `fire`、`smoke` |
| `plate` | 448 × 448 | 0.25 | `leftover_food`、`sauce` |

## 餐盘标注与微调

四张 CVAT 标注照片按餐盘划分，意面、沙拉、碎屑用于训练，豆类用于验证。训练集共有 6 个固体剩菜多边形和 2 个酱汁多边形。[标注说明](annotations/plate-demo/标注说明.md) · [CVAT 标注演示视频](annotations/plate-demo/CVAT-剩菜与酱汁标注演示.mp4) · [YOLO 分割数据包](annotations/plate-demo/plate-demo-yolo-seg.zip)

复现时，在有 MPS 的 Apple Silicon Mac 上准备独立的训练环境。下载链接中的 `yolov8_foodseg103.pt` 作为初始权重，再执行训练脚本。脚本按 [data.yaml](annotations/plate-demo/yolo/data.yaml) 读取分组，并将最后一轮权重导出成 ONNX。[初始模型及文件](https://huggingface.co/magnusdtd/yolov8-foodseg103/tree/cd5730d1f55638b304a9ec249931301e069d3f88)

```sh
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python 'ultralytics==8.4.231' scipy onnx onnxruntime onnxslim
ULTRALYTICS_SAFE_LOAD=1 .venv-train/bin/python annotations/plate-demo/train.py /path/to/yolov8_foodseg103.pt ./runs
```

| 想查看的内容 | 仓库位置 |
| --- | --- |
| 页面、抽帧与标注叠加 | [src/main.jsx](src/main.jsx) · [src/detect.js](src/detect.js) |
| 模型选择与推理 | [server/app.py](server/app.py) · [餐盘掩膜解码](server/food.py) |
| 微调参数及产物 | [训练脚本](annotations/plate-demo/train.py) · [微调权重](server/models/plate-leftovers.pt) · [推理权重](server/models/plate-leftovers.onnx) |

## 模型与素材来源

- 安全帽模式使用 Construction Site Safety Hazards v0.3，其模型页标注 AGPL-3.0。设备间与切割作业图取自 Hard Hat Detection，公交站图片取自 Ultralytics 示例。[模型及示例合辑](https://huggingface.co/constructelligence/construction-site-safety-hazards) · [工地照片](https://huggingface.co/datasets/keremberke/hard-hat-detection) · [公交站照片](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets)
- 火烟模式使用 CCTV-AI 的 YOLOv8n 权重。车辆样图截取自演示视频约 2.75 秒处。[火烟模型](https://huggingface.co/fiacecson20/cctv-ai-fire-smoke) · [演示视频出处](https://github.com/spacewalk01/yolov5-fire-detection/blob/main/input.mp4)
- 餐盘模型从 FoodSeg103 权重微调而来。意面、豆类、沙拉、碎屑和红酱盘分别裁自原数据集的 tray5、tray1、tray6、tray7 和 tray2。微调数据中的多边形为本项目标注。[初始权重](https://huggingface.co/magnusdtd/yolov8-foodseg103) · [原始餐盘照片](https://github.com/Piero24/Food-recognition-and-leftover-estimation/tree/d2cf1d17645c9506f6077e2b96d0e7989c23471e/dataset)
