"""Định vị ly bằng NanoDet-Plus 416 (OpenCV Zoo, COCO)."""

from threading import Lock

import cv2
import numpy as np


class CupDetector:
    SIZE = 416

    def __init__(self, path):
        self.net = cv2.dnn.readNet(str(path))
        self.lock = Lock()

    def detect(self, image):
        height, width = image.shape[:2]
        # Với phông trắng, xác minh từng vùng tiền cảnh trước khi lấy cả thân ly.
        ratio = min(1, 768 / max(height, width))
        thumb = cv2.resize(image, (max(1, round(width*ratio)), max(1, round(height*ratio))))
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        if gray.std() < 4:
            return []
        border = np.concatenate([gray[0], gray[-1], gray[:,0], gray[:,-1]])
        if (border > 240).mean() > .8:
            shapes = cv2.findContours((gray < 200).astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)[0]
            isolated = []
            for contour in sorted(shapes, key=cv2.contourArea, reverse=True)[:8]:
                x, y, w, h = cv2.boundingRect(contour)
                if h < .22 * len(gray) or w < 24 or not .25 < w / h < 1.45:
                    continue
                local = thumb[max(y-10,0):y+h+10, max(x-10,0):x+w+10]
                candidates = self._infer(local)
                if any(b[2]*b[3] > w*h*.4 and score >= .25 for b, score in candidates):
                    isolated.append([round(v / ratio) for v in (x,y,w,h)])
            if isolated:
                return sorted(isolated)

        candidates = self._infer(image)
        # Thử thêm viền cho ảnh cận cảnh khi thiếu khung ly chính.
        if sum(b[2]*b[3] > .12*width*height and s >= .30 for b,s in candidates) < 2:
            pad = int(max(thumb.shape[:2]) * .4)
            framed = cv2.copyMakeBorder(thumb, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                        value=(128,128,128))
            extra = self._infer(framed)
            if not any(b[2]*b[3] > .25*thumb.shape[0]*thumb.shape[1] and s >= .3 for b,s in extra):
                extra.extend(self._infer(cv2.cvtColor(framed, cv2.COLOR_BGR2RGB)))
            for (x,y,w,h), score in extra:
                x1, y1 = max(0,round((x-pad)/ratio)), max(0,round((y-pad)/ratio))
                x2, y2 = min(width,round((x+w-pad)/ratio)), min(height,round((y+h-pad)/ratio))
                if x2 > x1 and y2 > y1:
                    candidates.append(([x1,y1,x2-x1,y2-y1],score))
        candidates = [(b,s) for b,s in candidates if s >= .25 and b[3] > .18*height
                      and .24 < b[2]/b[3] < 1.65 and b[2]*b[3] > .025*width*height]
        if not candidates:
            return []
        biggest = max(b[2]*b[3] for b,_ in candidates)
        kept = []
        for (x,y,w,h),_ in sorted(candidates, key=lambda pair: -pair[1]):
            if w*h < .25*biggest:
                continue
            if any(abs(x+w/2-a-u/2) < .5*max(w,u) and abs(y+h/2-b-v/2) < .55*max(h,v)
                   for a,b,u,v in kept):
                continue
            kept.append([x,y,w,h])
        return sorted(kept)

    def _infer(self, image):
        height, width = image.shape[:2]
        scale = self.SIZE / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.SIZE - w) // 2, (self.SIZE - h) // 2
        canvas = np.zeros((self.SIZE, self.SIZE, 3), np.float32)
        canvas[top:top+h, left:left+w] = cv2.resize(image, (w, h))
        canvas -= (103.53, 116.28, 123.675)
        canvas /= (57.375, 57.12, 58.395)
        with self.lock:
            self.net.setInput(cv2.dnn.blobFromImage(canvas))
            outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())

        # Ghép điểm lớp và tọa độ theo kích thước lưới, độc lập thứ tự đầu ra.
        levels = {(a.shape[1], a.shape[2]): a[0] for a in outputs}
        boxes, scores = [], []
        for stride in (8, 16, 32):
            side = self.SIZE // stride
            count = side * side
            classes = levels[count, 80]
            # COCO: 40 = wine glass, 41 = cup.
            score = classes[:, 40:42].max(axis=1)
            idx = np.flatnonzero((score >= .18) & (score == classes.max(axis=1)))
            if not idx.size:
                continue
            logits = levels[count, 32][idx].reshape(-1, 4, 8)
            weights = np.exp(logits - logits.max(axis=2, keepdims=True))
            offsets = (weights @ np.arange(8)) / weights.sum(axis=2) * stride
            cx = (idx % side + .5) * stride - .5 - left
            cy = (idx // side + .5) * stride - .5 - top
            edges = np.stack([cx, cy, cx, cy], axis=1) + offsets * [-1,-1,1,1]
            for (x1,y1,x2,y2), confidence in zip(np.rint(edges / scale).astype(int), score[idx]):
                x1, y1, x2, y2 = max(0,x1), max(0,y1), min(width,x2), min(height,y2)
                if min(x2-x1, y2-y1) >= 24:
                    boxes.append([int(x1),int(y1),int(x2-x1),int(y2-y1)])
                    scores.append(float(confidence))
        keep = cv2.dnn.NMSBoxes(boxes, scores, .18, .4)
        return sorted([(boxes[i], scores[i]) for i in keep], key=lambda item: item[0][0])
