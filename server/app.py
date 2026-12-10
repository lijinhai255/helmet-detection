"""安全视觉工作台的本地 HTTP 服务。

一次 POST 对应一帧 JPEG。mode 选定已训练的 YOLO 模型，detect 给出当前帧的类别、分数和框。
餐盘模式返回分割轮廓。浏览器负责播放、抽帧和绘制标注，推理期间复用已加载的 ONNX 网络。
"""
import json
import os
import re
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from food import food_regions

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'server' / 'models'
# 配置记录 PPE 模型训练时的完整类别顺序，枚举下标要与模型的输出通道一致。
CONFIG = json.loads((MODELS / 'config.json').read_text())
cv2.setNumThreads(4)


class Detector:
    """把一个网络与它自己的输入尺寸、类别表、显示阈值和推理锁放在一起。"""

    def __init__(self, file, size, labels, threshold, *, segmentation=False):
        self.network = cv2.dnn.readNetFromONNX(str(MODELS / file))
        self.size = size
        self.labels = labels
        self.threshold = threshold
        self.segmentation = segmentation
        self.lock = threading.Lock()


# 训练时，带框和类别的样本决定网络要学习哪些视觉特征。这里加载的是训练完成的网络。
# 类别编号只在各自模型内有效。例如编号 1 在 PPE 模型表示安全帽，在火烟模型表示烟雾。
# PPE 共输出 14 类，先保留原始编号，稍后只展示 1、2。no-hardhat 来自专门训练的类别。
# 火烟模型的两个输出通道依次为 fire、smoke。0.25 和 0.40 是各自的候选框分数阈值。
detectors = {
    'helmet': Detector('helmets.onnx', CONFIG['imgsz'],
                       {i: name for i, name in enumerate(CONFIG['classes']) if name in {'hardhat', 'no-hardhat'}}, .25),
    'fire': Detector('fire-smoke.onnx', 320, {0: 'fire', 1: 'smoke'}, .40),
    'plate': Detector('plate-leftovers.onnx', 448, {0: 'leftover_food', 1: 'sauce'}, .25, segmentation=True),
}


def detect(image, detector):
    """接受 OpenCV 解码的 BGR 图像，返回 detections 和 elapsedMs。

    每个结果的 box 依次为左、上、右、下，占原图宽高的比例。score 为模型对该候选框
    所选类别的置信分数。耗时从预处理算到框还原完成，浏览器的视频解码和网络往返另计。
    """
    size = detector.size
    start = time.perf_counter()
    height, width = image.shape[:2]
    # 等比缩放到输入正方形，再用灰色补边（letterbox）。w、h 是有效图像尺寸，
    # dx、dy 是左边和上边的填充量。还原检测框时需要用同一组值。
    ratio = size / max(width, height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    dx, dy = (size - w) // 2, (size - h) // 2
    square = np.full((size, size, 3), 114, dtype=np.uint8)
    square[dy:dy+h, dx:dx+w] = cv2.resize(image, (w, h))
    # OpenCV 读入 BGR 像素。这里交换为 RGB，将 0～255 缩放至 0～1，
    # 并整理为模型所需的 [批次, 通道, 高, 宽]，本次批次大小是 1。
    blob = cv2.dnn.blobFromImage(square, 1/255., swapRB=True)
    # setInput 会更新网络内部状态。同一模型的 setInput 和 forward 一起加锁，
    # 防止并发请求错用另一帧的输入。复制输出后即可释放锁，继续独立处理各自的结果。
    with detector.lock:
        detector.network.setInput(blob)
        if detector.segmentation:
            # 分割模型会额外输出原型掩膜。复制两个张量后即可解锁，独立解码轮廓。
            predictions, prototypes = [a.copy() for a in detector.network.forward(['output0', 'output1'])]
        else:
            candidates = detector.network.forward()[0].T.copy()
    if detector.segmentation:
        result = food_regions(predictions, prototypes, size, (dx, dy, w, h), detector.threshold, detector.labels)
        return {**result, 'elapsedMs': round((time.perf_counter()-start)*1000)}
    # 两个目标检测模型的输出都是 [1, 4+C, N]：
    # C 是类别数，N 是候选框数量。[0].T 将其变成 N 行，每行对应一个候选区域。
    # 每行的前四项是中心坐标 cx、cy 及宽高 w、h（输入图像像素），后面 C 项是类别分数。
    # 举例：火烟模型某行末两项若为 [0.12, 0.81]，argmax 得 1（烟雾），max 得分 0.81。
    # 每一行独立选类别，因此同一帧可以同时保留火焰框和烟雾框。
    classes = candidates[:, 4:].argmax(axis=1)
    scores = candidates[:, 4:].max(axis=1)
    # 先在模型的全部类别里取最高分，再过滤展示类别。这样一个最高分为 person 的 PPE 框，
    # 即使安全帽通道也有一些分数，也不会被当作头部展示。
    keep = np.isin(classes, list(detector.labels)) & (scores >= detector.threshold)
    boxes, scores, classes = candidates[keep, :4].copy(), scores[keep], classes[keep]
    # OpenCV 的 NMS 接口使用 [左上角 x, 左上角 y, 宽, 高]，所以从中心坐标减去一半宽高。
    boxes[:, :2] -= boxes[:, 2:] / 2
    hits = []
    if len(boxes):
        # 按类别做非极大值抑制（NMS）：同类框的交并比 IoU 超过 0.45 时，抑制较低分的框。
        # 火焰和烟雾属于不同类别，两类的框允许重叠。
        indices = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), detector.threshold, .45)
        for index in indices:
            x, y, bw, bh = boxes[index]
            # 先去掉补边偏移，再除以有效图像宽高，得到原图相对坐标。
            # clip 把伸出画面的边截到 [0, 1]，后面的宽高检查会丢掉没有可见面积的框。
            left, top, right, bottom = np.clip([(x-dx)/w, (y-dy)/h, (x+bw-dx)/w, (y+bh-dy)/h], 0, 1)
            if right > left and bottom > top:
                # 用当前模型自己的类别表把编号译为标签，交给前端映射为中文和颜色。
                hits.append(dict(label=detector.labels[classes[index]], score=float(scores[index]),
                                 box=[float(v) for v in (left, top, right, bottom)]))
    return dict(detections=hits, elapsedMs=round((time.perf_counter()-start)*1000))


class Handler(SimpleHTTPRequestHandler):
    """同一地址提供静态页面、视频文件和单帧检测 API。"""

    def do_GET(self):
        # 普通静态资源由标准库提供。视频拖动进度条时，浏览器会用 Range 请求部分 MP4 字节。
        path = Path(self.translate_path(self.path))
        byte_range = self.headers.get('Range')
        if not byte_range or path.suffix.lower() != '.mp4' or not path.is_file():
            return super().do_GET()
        length = path.stat().st_size
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', byte_range)
        if not match or not any(match.groups()):
            return self.send_error(400, 'Invalid byte range')
        # 支持指定区间、从某处到末尾、末尾若干字节；Content-Range 的结束下标包含在内。
        first, last = match.groups()
        start = int(first) if first else max(length - int(last), 0)
        end = min(int(last), length-1) if first and last else length-1
        if not 0 <= start <= end:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{length}')
            self.end_headers()
            return
        self.send_response(206)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Range', f'bytes {start}-{end}/{length}')
        # 按块回传此次请求的字节，浏览器再次拖动进度条时可能主动关闭旧连接。
        remaining = end - start + 1
        self.send_header('Content-Length', str(remaining))
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start)
            try:
                while remaining:
                    chunk = stream.read(min(remaining, 64 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def reply(self, status, data):
        # 禁止缓存逐帧结果，显式指定 UTF-8 以便前端直接显示中文错误信息。
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != '/api/detect':
            return self.reply(404, {'error': '检测接口不存在'})
        # 从 /api/detect?mode=fire 或 mode=helmet 选择允许的模型；旧调用省略 mode 时用安全帽模型。
        mode = parse_qs(url.query).get('mode', ['helmet'])[0]
        if mode not in detectors:
            return self.reply(400, {'error': '未知的检测模型'})
        # 前端将本地素材统一为 JPEG 帧。限制单次请求体大小后，再读取和解码。
        if self.headers.get_content_type() != 'image/jpeg':
            return self.reply(415, {'error': '检测接口需要 JPEG 图像帧'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            length = 0
        if not 0 < length <= 12 * 1024 * 1024:
            return self.reply(413, {'error': '图像帧为空或过大'})
        try:
            # 在内存中把请求字节解码为 BGR，随后用本次 mode 对应的网络推理。
            frame = cv2.imdecode(np.frombuffer(self.rfile.read(length), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return self.reply(400, {'error': '无法解码这张图片'})
            return self.reply(200, detect(frame, detectors[mode]))
        except (BrokenPipeError, ConnectionResetError):
            return
        except cv2.error:
            return self.reply(422, {'error': '无法处理这张图片'})


if __name__ == '__main__':
    dist = ROOT / 'dist'
    if not (dist / 'index.html').is_file():
        raise SystemExit('请先运行 pnpm build')
    port = int(os.environ.get('PORT', '5186'))
    # 本机默认使用回环地址。容器通过 HOST 接受来自反向代理的请求。
    host = os.environ.get('HOST', '127.0.0.1')
    httpd = ThreadingHTTPServer((host, port), partial(Handler, directory=str(dist)))
    print(f'视觉检测服务 http://{host}:{port}', flush=True)
    httpd.serve_forever()
