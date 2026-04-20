import cv2
import os
import time
from ultralytics import YOLO
from pathlib import Path

class CarTracker:
    """
    Efikasna detekcija i brojanje automobila s tracking-om.
    Koristi YOLOv8 nano model za bržu obradu.
    """
    
    def __init__(self, model="yolov8n.pt", conf=0.5, device='cpu'):
        """
        Args:
            model: Zazna modela (n=nano, s=small, m=medium)
            conf: Prag pouzdanosti (0-1)
            device: GPU ili CPU
        """
        print(f"\n[INFO] Učitavanje {model} modela...")
        self.model = YOLO(model)
        self.conf = conf
        self.device = device
        
        # Tracking podatci
        self.tracked_ids = set()
        self.frame_count = 0
        self.cars_in_frame = 0
        
        # FPS brojač
        self.fps = 0
        self.prev_time = time.time()
        
        print(f"[✓] Model učitan na {self.device}\n")
    
    def process_video(self, video_path, save_output=False):
        """
        Procesiraj video s detekcijom i tracking-om.
        """
        if not os.path.exists(video_path):
            print(f"[ERROR] Video ne postoji: {video_path}")
            return None
        
        print(f"[INFO] Otvaranje videa: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[INFO] Rezolucija: {width}x{height} | FPS: {fps:.1f} | Frames: {total_frames}")
        
        # Kreiraj VideoWriter ako trebamo spremi video
        out = None
        if save_output:
            output_path = video_path.replace('.mp4', '_detected.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[INFO] Snimiram: {output_path}")
        
        print("\n[✓] Počinjem s detekcijom...\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Izračunaj FPS
            current_time = time.time()
            fps = 1 / (current_time - self.prev_time + 0.001)
            self.prev_time = current_time
            
            # Detekcija s tracking-om
            results = self.model.track(
                frame,
                conf=self.conf,
                persist=True,
                verbose=False
            )
            
            frame_annotated = frame.copy()
            self.cars_in_frame = 0
            
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None:
                    boxes = result.boxes
                    
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        
                        # Filtriraj samo automobile (COCO class 2)
                        if cls_id != 2:
                            continue
                        
                        # Dohvati tracking ID
                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            self.tracked_ids.add(track_id)
                        
                        self.cars_in_frame += 1
                        conf = box.conf[0].item()
                        
                        # Nacrtaj bounding box
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame_annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Label
                        label = f"ID: {track_id} ({conf:.2f})" if box.id is not None else f"({conf:.2f})"
                        cv2.putText(frame_annotated, label, (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Prikaži statistiku na frame-u
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(frame_annotated, fps_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            stats_text = f"Frame: {self.frame_count}/{total_frames}"
            cv2.putText(frame_annotated, stats_text, (10, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cars_text = f"Automobili u frame: {self.cars_in_frame}"
            cv2.putText(frame_annotated, cars_text, (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            total_text = f"Total unique: {len(self.tracked_ids)}"
            cv2.putText(frame_annotated, total_text, (10, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Spremi frame
            if out:
                out.write(frame_annotated)
            
            # Prikaži
            cv2.imshow('Car Tracking - YOLOv8', frame_annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[!] Zaustavljam...")
                break
            
            # Progres svaki 50. frame
            if self.frame_count % 50 == 0:
                progress = (self.frame_count / total_frames) * 100
                print(f"[{progress:5.1f}%] Frame {self.frame_count}/{total_frames} | "
                      f"Automobili: {len(self.tracked_ids)}")
        
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        return self._print_summary()
    
    def _print_summary(self):
        """Ispiši konačnu statistiku."""
        print("\n" + "="*60)
        print("STATISTIKA DETEKCIJE")
        print("="*60)
        print(f"Ukupno obrađenih frames: {self.frame_count}")
        print(f"Jedinstvenih automobila (tracking IDs): {len(self.tracked_ids)}")
        print("="*60 + "\n")
        
        return {
            'total_frames': self.frame_count,
            'unique_cars': len(self.tracked_ids),
            'tracked_ids': self.tracked_ids
        }
    
    def process_all_videos(self, folder=".", save_output=False):
        """Procesiraj sve video datoteke u mapi."""
        folder = Path(folder)
        
        # Pronađi sve videe
        videos = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
        
        if not videos:
            print("[ERROR] Nema video datoteka!")
            return
        
        print(f"\n[INFO] Pronašao sam {len(videos)} video(a):\n")
        for v in videos:
            print(f"  - {v.name}")
        
        results = {}
        
        for video_path in sorted(videos):
            print(f"\n{'='*60}")
            print(f"OBRAĐUJEM: {video_path.name}")
            print(f"{'='*60}\n")
            
            result = self.process_video(str(video_path), save_output)
            results[video_path.name] = result
            
            # Reset za sljedeći video
            self.tracked_ids = set()
            self.frame_count = 0
        
        # Finalna statistika
        self._print_all_stats(results)
    
    def _print_all_stats(self, results):
        """Ispiši statistiku za sve videe."""
        print("\n" + "="*60)
        print("KONAČNA STATISTIKA - SVI VIDEI")
        print("="*60)
        
        total_unique = set()
        
        for video_name, stats in results.items():
            print(f"\n{video_name}:")
            print(f"  Frames: {stats['total_frames']}")
            print(f"  Jedinstveni automobili: {stats['unique_cars']}")
            total_unique.update(stats['tracked_ids'])
        
        print(f"\n{'='*60}")
        print(f"UKUPNO JEDINSTVENIH AUTOMOBILA: {len(total_unique)}")
        print(f"{'='*60}\n")


def main():
    # Kreiraj tracker
    tracker = CarTracker(
        model="yolov8n.pt",  # Nano model - najbrži
        conf=0.5,             # Prag pouzdanosti
        device='cpu'          # CPU (GPU ako je dostupan)
    )
    
    # Pronađi videe
    project_dir = Path(__file__).parent
    videos = list(project_dir.glob("*.mp4")) + list(project_dir.glob("*.avi"))
    
    if not videos:
        print("[ERROR] Nema video datoteka!")
        return
    
    # Obradi prvi video
    print(f"\n[INFO] Koristim video: {videos[0].name}\n")
    tracker.process_video(str(videos[0]), save_output=False)


if __name__ == "__main__":
    main()
