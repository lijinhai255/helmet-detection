"""将双类别餐盘分割网络的两个输出还原为原图上的剩菜和酱汁轮廓。"""
import cv2
import numpy as np


def food_regions(predictions, prototypes, size, content, threshold, labels):
    dx, dy, width, height = content  # letterbox 中实际图像的范围
    masks = prototypes[0]
    candidates = predictions[0].T
    # 每行依次包含框、食物类别分数和原型系数。训练集把 0 定义为固体剩菜。
    classes = candidates[:, 4:-len(masks)]
    if classes.shape[1] != len(labels):
        raise ValueError("餐盘模型的输出通道与类别配置不一致")
    class_ids = classes.argmax(axis=1)
    scores = classes.max(axis=1)
    keep = scores >= threshold
    candidates, scores, class_ids = candidates[keep], scores[keep], class_ids[keep]
    boxes = candidates[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    union = np.zeros((height, width), dtype=np.uint8)
    regions = []
    # 同类别内部去重，避免相邻的酱汁和固体剩菜相互抑制。
    indices = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), class_ids.tolist(),
                                      threshold, .45) if len(boxes) else []
    for index in indices:
        x, y, bw, bh = boxes[index]
        x0, y0 = max(dx, int(np.floor(x))), max(dy, int(np.floor(y)))
        x1, y1 = min(dx + width, int(np.ceil(x + bw))), min(dy + height, int(np.ceil(y + bh)))
        if x1 <= x0 or y1 <= y0:
            continue
        logits = candidates[index, -len(masks):] @ masks.reshape(len(masks), -1)
        plane = cv2.resize(logits.reshape(masks.shape[1:]), (size, size))
        binary = (plane[y0:y1, x0:x1] > 0).astype(np.uint8)
        # RETR_CCOMP 同时保留外轮廓与孔洞，前端对这些子路径使用 evenodd 填充。
        contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        rings = []
        for contour in contours:
            points = cv2.approxPolyDP(contour, .65, True).reshape(-1, 2)
            if len(points) >= 3:
                rings.append([[round((int(px)+x0-dx+.5)/width, 5),
                               round((int(py)+y0-dy+.5)/height, 5)] for px, py in points])
        if rings:
            union[y0-dy:y1-dy, x0-dx:x1-dx] |= binary
            regions.append(dict(label=labels[int(class_ids[index])], score=float(scores[index]), rings=rings))
    # 分母是整张有效图的像素。重叠掩膜只计算一次，补边不参与统计。
    return dict(detections=regions, frameCoverage=float(union.mean()))
