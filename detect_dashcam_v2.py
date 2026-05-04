import cv2
import numpy as np
import os
import time
from collections import OrderedDict


class DashcamDetector:
    def __init__(self, w=640, h=360, skip=1, min_area=500, max_area=35000):
        self.w = w
        self.h = h
        self.skip = skip
        self.min_area = min_area
        self.max_area = max_area

        self.avg = None
        self.prev = None

        self.tracks = OrderedDict()
        self.unique = set()
        self.next_id = 1
        self.frame_n = 0
        self.fps_log = []
        self.max_age = 12

        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        self.warmup = 25

    def _prepare(self, frm):
        g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(g)

    def _motion_mask(self, g):
        if self.avg is None:
            self.avg = np.float32(g)
            self.prev = g.copy()
            return np.zeros((self.h, self.w), np.uint8)

        d1 = cv2.absdiff(self.prev, g)
        _, m1 = cv2.threshold(d1, 28, 255, cv2.THRESH_BINARY)

        cv2.accumulateWeighted(np.float32(g), self.avg, 0.04)
        d2 = cv2.absdiff(g, cv2.convertScaleAbs(self.avg))
        _, m2 = cv2.threshold(d2, 45, 255, cv2.THRESH_BINARY)

        combined = cv2.bitwise_and(m1, m2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self.k_open, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self.k_close, iterations=4)
        combined = cv2.dilate(combined, self.k_dil, iterations=2)

        self.prev = g.copy()
        return combined

    def _find_vehicles(self, mask):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        road_top = int(self.h * 0.18)

        for c in cnts:
            a = cv2.contourArea(c)
            if a < self.min_area or a > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            ar = w / float(h)
            if ar < 0.7 or ar > 3.0:
                continue
            if y + h < road_top:
                continue
            sol = a / (w * h) if w * h else 0
            if sol < 0.4:
                continue
            cy = y + h / 2.0
            ew = max(25, int(60 * (1 - cy / self.h) + 30))
            wr = w / float(ew)
            if wr < 0.4 or wr > 3.5:
                continue
            dets.append((x, y, x + w, y + h))
        return dets

    def _associate(self, dets):
        if not self.tracks:
            for d in dets:
                tid = self.next_id
                self.next_id += 1
                self.unique.add(tid)
                self.tracks[tid] = {'b': d, 'age': 0}
            return
        mt, md = set(), set()
        for tid, tr in self.tracks.items():
            if tid in mt:
                continue
            bi, bj = 0, -1
            for di, d in enumerate(dets):
                if di in md:
                    continue
                i = self._iou(tr['b'], d)
                if i > bi:
                    bi, bj = i, di
            if bi > 0.2:
                self.tracks[tid]['b'] = dets[bj]
                self.tracks[tid]['age'] = 0
                mt.add(tid)
                md.add(bj)
        for di, d in enumerate(dets):
            if di not in md:
                tid = self.next_id
                self.next_id += 1
                self.unique.add(tid)
                self.tracks[tid] = {'b': d, 'age': 0}
        for tid in list(self.tracks):
            if tid not in mt:
                self.tracks[tid]['age'] += 1
        self.tracks = OrderedDict((t, v) for t, v in self.tracks.items() if v['age'] < self.max_age)

    @staticmethod
    def _iou(a, b):
        xa, ya = max(a[0], b[0]), max(a[1], b[1])
        xb, yb = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        if not inter:
            return 0
        return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

    def run(self, path, show=True):
        if not os.path.exists(path):
            print(f"[X] {path} not found"); return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"[X] Can't open {path}"); return

        fps_vid = cap.get(cv2.CAP_PROP_FPS)
        ow, oh = int(cap.get(3)), int(cap.get(4))
        print(f"[i] {os.path.basename(path)} | {ow}x{oh} @ {fps_vid:.1f}")
        print(f"[i] Processing: {self.w}x{self.h}, skip={self.skip}")
        print("-" * 48)

        out = cv2.VideoWriter(
            os.path.splitext(path)[0] + '_dc.mp4',
            cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (self.w, self.h)
        )

        while True:
            ret, frm = cap.read()
            if not ret:
                break
            self.frame_n += 1
            if self.frame_n % self.skip:
                if show:
                    cv2.putText(frm, f"V: {len(self.unique)}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow("Dashcam", frm)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            t0 = time.time()
            r = cv2.resize(frm, (self.w, self.h))
            g = self._prepare(r)
            m = self._motion_mask(g)
            ds = self._find_vehicles(m)
            self._associate(ds)

            d = r.copy()
            for tid, tr in self.tracks.items():
                if tr['age'] > 6:
                    continue
                x1, y1, x2, y2 = tr['b']
                cv2.rectangle(d, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(d, f"V-{tid}", (x1, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(d, f"Vehicles: {len(self.unique)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(d, f"Frame: {self.frame_n}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,)*3, 1)

            elapsed = (time.time() - t0) * 1000
            cfps = 1000.0 / elapsed if elapsed else 0
            self.fps_log.append(cfps)
            afps = np.mean(self.fps_log[-30:])
            cv2.putText(d, f"FPS: {cfps:.1f} (avg: {afps:.1f})", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            out.write(d)
            if show:
                cv2.imshow("Dashcam", d)
                cv2.imshow("Motion", cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if self.frame_n % 150 == 0:
                print(f"  F{self.frame_n} | FPS:{cfps:.1f} | U:{len(self.unique)} | A:{len(self.tracks)}")

        cap.release(); out.release(); cv2.destroyAllWindows()
        if self.fps_log:
            print("-" * 48)
            print(f"[R] Vehicles: {len(self.unique)} | FPS avg: {np.mean(self.fps_log):.1f}")
        return {'u': len(self.unique), 'f': self.frame_n, 'fps': np.mean(self.fps_log) if self.fps_log else 0}

    def reset(self):
        self.avg = self.prev = None
        self.tracks = OrderedDict()
        self.unique = set()
        self.next_id = 1
        self.frame_n = 0
        self.fps_log = []


def main():
    det = DashcamDetector(640, 360, skip=1, min_area=400)
    for v in ['DayDrive1.mp4', 'DayDrive2.mp4', 'NightDrive1.mp4']:
        print(f"\n{'='*48}\n=== {v} ===\n{'='*48}")
        det.run(v, show=True)
        det.reset()

if __name__ == "__main__":
    main()
