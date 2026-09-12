import ctypes
import cv2
import os
import queue
import time
import threading
import torch
from ctypes import wintypes
from ultralytics import YOLO
from pathlib import Path

torch.set_num_threads(12)
cv2.setNumThreads(0)

kernel32 = ctypes.windll.kernel32

# OpenCV 5.x na Windowsu vraca 0 za strelice iz cv2.waitKey (nemoguce razlikovati).
# Zato koristimo niskorazinski keyboard hook (WH_KEYBOARD_LL) koji hvata prave VK kodove.
VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN = 0x25, 0x26, 0x27, 0x28
ARROW_VKS = {VK_LEFT: -5, VK_RIGHT: 5, VK_UP: 10, VK_DOWN: -10}  # sekundi


class ArrowKeyHook:
    WH_KEYBOARD_LL = 13
    WM_KEYDOWN = 0x100

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_void_p),
        ]

    def __init__(self):
        self.keys = queue.Queue()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetMessageW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, wintypes.HHOOK, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._tid = kernel32.GetCurrentThreadId() if kernel32 else None
        self._cb = ctypes.WINFUNCTYPE(
            wintypes.LPARAM, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        )(self._proc)
        self._hook = user32.SetWindowsHookExW(
            self.WH_KEYBOARD_LL, self._cb, None, 0
        )
        msg = wintypes.MSG()
        while not self._stop.is_set():
            res = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if res <= 0:
                break
        if self._hook:
            user32.UnhookWindowsHookEx(self._hook)
            self._hook = None

    def _proc(self, nCode, wParam, lParam):
        if nCode >= 0 and wParam == self.WM_KEYDOWN:
            data = ctypes.cast(
                lParam, ctypes.POINTER(self.KBDLLHOOKSTRUCT)
            ).contents
            if data.vkCode in ARROW_VKS:
                self.keys.put_nowait(data.vkCode)
        if self._hook:
            return ctypes.windll.user32.CallNextHookEx(self._hook, nCode, wParam, lParam)
        return 0

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.keys.get_nowait())
            except queue.Empty:
                break
        return out

    def stop(self):
        self._stop.set()
        if self._tid:
            # budi GetMessageW da se thread zatvori
            ctypes.windll.user32.PostThreadMessageW(self._tid, 0, 0, 0)


class FastCarDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.45, iou=0.5, use_tensorrt=False):
        print("[INFO] Ucitavanje modela...")

        if use_tensorrt:
            engine_path = model_path.replace(".pt", ".engine")
            if not os.path.exists(engine_path):
                print(f"[INFO] Kreiram TensorRT model: {engine_path}...")
                try:
                    pt_model = YOLO(model_path)
                    pt_model.export(format="engine", device=0)
                    model_path = engine_path
                except Exception as e:
                    print(f"[WARNING] Nije moguce kreirati TensorRT: {e}")
            else:
                print(f"[INFO] Koristim TensorRT: {engine_path}")
                model_path = engine_path

        base_path = Path(model_path)
        engine_name = "pytorch"

        def _ov_dir(suffix):
            d = base_path.with_name(base_path.stem + suffix)
            return d if d.is_dir() else None

        pick = _ov_dir("_int8_openvino_model") or _ov_dir("_openvino_model")

        if pick is not None:
            model_path = str(pick)
            engine_name = "openvino" if "_int8" not in pick.name else "openvino-int8"

        self.model = YOLO(model_path)
        self.engine = engine_name
        self.conf = conf
        self.iou = iou
        self.frame_count = 0
        self.total_cars = set()

        self.fps = 0
        self.prev_time = time.time()
        self.fps_avg = 0
        self.fps_history = []

        # Shared state between producer (detection) and consumer (display) threads
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self.display_frame = None
        self.paused = False
        self.seek_target = None
        self.finished = False
        self.last_car_count = 0
        self.det_fps = 0
        self.tracker_dirty = False

        self.arrow_hook = ArrowKeyHook()
        self.arrow_hook.start()

        print(f"[OK] Model ucitan [{engine_name}] - Confidence: {conf}, IoU: {iou}\n")

    def _seek(self, cap, target_frame, total_frames):
        target_frame = max(0, min(target_frame, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    def _draw_overlay(self, frame, fps_text, det_text, frame_text, cars_text, total_text, paused):
        h = frame.shape[0]
        pad = 10
        font = cv2.FONT_HERSHEY_SIMPLEX

        strip = frame[0:128].copy()
        cv2.rectangle(strip, (0, 0), (frame.shape[1], 128), (0, 0, 0), -1)
        frame[0:128] = cv2.addWeighted(strip, 0.5, frame[0:128], 0.5, 0)

        lines = [
            (fps_text, 0.65, (0, 255, 255), 24),
            (frame_text, 0.5, (0, 255, 0), 50),
            (cars_text, 0.5, (255, 0, 0), 76),
            (total_text, 0.55, (0, 0, 255), 102),
            (det_text, 0.4, (200, 200, 200), 120),
        ]
        for text, scale, color, y in lines:
            cv2.putText(frame, text, (pad, y), font, scale, color, 2)

        if paused:
            cv2.putText(frame, "PAUSED", (pad, h - 14), font, 0.8, (0, 0, 255), 2)

        ctrl = "SPACE:Pause | <->:5s | ^v:10s | q:Quit"
        cv2.putText(frame, ctrl, (pad, h - 38), font, 0.4, (180, 180, 180), 1)

    def _producer(self, cap, imgsz, skip_frames, fps_orig, total_frames, total_duration):
        skip_counter = 0
        tracker_dirty = True

        while not self._stop.is_set():
            with self.lock:
                paused = self.paused
                seek = self.seek_target
                self.seek_target = None

            if seek is not None:
                self._seek(cap, seek, total_frames)
                with self.lock:
                    self.frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                tracker_dirty = True
                with self.lock:
                    self.fps_history.clear()
                    self.prev_time = time.time()
                continue

            if paused:
                time.sleep(0.02)
                continue

            ret, frame = cap.read()
            if not ret:
                with self.lock:
                    self.finished = True
                break

            with self.lock:
                self.frame_count += 1

            if skip_counter < skip_frames:
                skip_counter += 1
                continue
            skip_counter = 0

            current_time = time.time()
            dt = current_time - self.prev_time
            self.fps = 1 / (dt + 0.001)
            with self.lock:
                self.prev_time = current_time
                self.fps_history.append(self.fps)
                if len(self.fps_history) > 30:
                    self.fps_history.pop(0)
                self.fps_avg = sum(self.fps_history) / len(self.fps_history)

            frame_display = cv2.resize(frame, (imgsz, imgsz))

            results = self.model.track(
                frame_display,
                conf=self.conf,
                iou=self.iou,
                persist=not tracker_dirty,
                verbose=False,
                tracker="bytetrack.yaml",
            )
            tracker_dirty = False

            last_car_count = 0

            if results and len(results):
                boxes = results[0].boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        if cls_id != 2:
                            continue

                        last_car_count += 1

                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            self.total_cars.add(track_id)

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            cv2.putText(
                                frame_display,
                                f"ID:{track_id}",
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.4,
                                (0, 255, 0),
                                1,
                            )

            with self.lock:
                self.last_car_count = last_car_count
                self.det_fps = self.fps_avg
                self.display_frame = frame_display

            if self.frame_count % 100 == 0:
                progress = (self.frame_count / total_frames) * 100
                print(
                    f"[{progress:5.1f}%] Frame {self.frame_count:5d}/{total_frames} | "
                    f"FPS: {self.fps_avg:6.1f} | Automobili: {len(self.total_cars):3d}"
                )

    def process_video(self, video_path, skip_frames=0, imgsz=480):
        if not os.path.exists(video_path):
            print(f"[ERROR] Video ne postoji: {video_path}")
            return

        cap = cv2.VideoCapture(video_path)

        fps_orig = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_duration = total_frames / fps_orig if fps_orig else 0
        video_name = Path(video_path).name

        print(f"[INFO] Video: {video_name} {width}x{height} @ {fps_orig:.1f}fps ({total_frames} frames)")
        print(f"[INFO] Detekcija: imgsz={imgsz}, skip_frames={skip_frames}, engine={self.engine}")
        print("[OK] Pocinjem s detekcijom...\n")

        window_name = f"FastCarDetector - {video_name}"

        producer = threading.Thread(
            target=self._producer,
            args=(cap, imgsz, skip_frames, fps_orig, total_frames, total_duration),
            daemon=True,
        )
        producer.start()

        last_show = time.time()
        fps = 0
        fps_hist = []
        exit_count = 0

        try:
            while True:
                with self.lock:
                    frame = self.display_frame
                    finished = self.finished
                    paused = self.paused
                    cars = self.last_car_count
                    total = len(self.total_cars)
                    fc = self.frame_count
                    det_fps = self.det_fps

                if frame is not None:
                    now = time.time()
                    dt = now - last_show
                    last_show = now
                    fps = 1 / (dt + 0.001)
                    fps_hist.append(fps)
                    if len(fps_hist) > 30:
                        fps_hist.pop(0)
                    disp_avg = sum(fps_hist) / len(fps_hist)

                    display = frame.copy()
                    elapsed = fc / fps_orig if fps_orig else 0
                    rem = total_duration - elapsed
                    ips = f"FPS: {fps:.1f} (avg: {disp_avg:.1f})"
                    dtxt = f"Detekcija: {det_fps:.1f} FPS"
                    ftxt = f"Frame: {fc}/{total_frames}  {elapsed:.1f}s / -{rem:.1f}s"
                    self._draw_overlay(display, ips, dtxt, ftxt, f"U kadru: {cars}", f"Ukupno: {total}", paused)
                    cv2.imshow(window_name, display)

                key = cv2.waitKey(33)

                if key != -1:
                    key_code = key & 0xFF
                    if key_code == ord("q"):
                        self._stop.set()
                        break
                    elif key_code == ord(" "):
                        with self.lock:
                            self.paused = not paused

                for vk in self.arrow_hook.drain():
                    delta = ARROW_VKS[vk]
                    with self.lock:
                        self.seek_target = (self.seek_target or fc) + int(fps_orig * delta)

                if finished:
                    exit_count += 1
                    if exit_count >= 2:
                        break
        except KeyboardInterrupt:
            self._stop.set()
        finally:
            self._stop.set()
            producer.join(timeout=3)
            self.arrow_hook.stop()
            self.arrow_hook._thread.join(timeout=1)
            cap.release()
            cv2.destroyAllWindows()

        with self.lock:
            final_hist = list(self.fps_history)
            avg_fps = sum(final_hist) / len(final_hist) if final_hist else 0

        print(f"\n{'='*60}")
        print(f"DETEKCIJA GOTOVA!")
        print(f"{'='*60}")
        print(f"Video: {video_name}")
        print(f"Obradeno frameova: {self.frame_count}")
        print(f"Jedinstveni automobili: {len(self.total_cars)}")
        print(f"Prosjecni detekcijski FPS: {avg_fps:.1f}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    video_files = list(
        dict.fromkeys(
            list(Path(".").glob("*.mp4"))
            + list(Path(".").glob("*.MP4"))
            + list(Path(".").glob("*.avi"))
            + list(Path(".").glob("*.AVI"))
        )
    )

    if not video_files:
        print("[ERROR] Nema video datoteka u mapi!")
        exit(1)

    video_path = str(video_files[0  ])
    print(f"\n[INFO] Koristim video: {Path(video_path).name}\n")

    detector = FastCarDetector(
        model_path="yolov8n.pt",
        conf=0.45,
        iou=0.5,
        use_tensorrt=False,
    )

    detector.process_video(video_path, skip_frames=1, imgsz=480)