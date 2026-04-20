import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import os
from pathlib import Path

class CarDetector:
    """
    Detektira i broji automobile u videu koristeći YOLOv8 model.
    Koristi tracking za precizno brojanje.
    """
    
    def __init__(self, model_name='yolov8s.pt', confidence=0.5, device=0):
        """
        Inicijalizacija detektora.
        
        Args:
            model_name: Naziv YOLO modela (yolov8s = small)
            confidence: Prag pouzdanosti za detekciju (0-1)
            device: GPU/CPU uređaj (0=GPU, 'cpu'=CPU)
        """
        print(f"[INFO] Učitavam YOLOv8 model: {model_name}...")
        self.model = YOLO(model_name)
        self.confidence = confidence
        
        # Pokušaj GPU, inače koristi CPU
        try:
            import torch
            if torch.cuda.is_available():
                print("[INFO] GPU je dostupan - korištenje GPU-a")
                self.model.to(0)
                self.device = 0
            else:
                print("[INFO] GPU nije dostupan - korištenje CPU-a")
                self.model.to('cpu')
                self.device = 'cpu'
        except Exception as e:
            print(f"[WARNING] Greška pri postavljanju device-a: {e}")
            print("[INFO] Korištenje CPU-a")
            self.model.to('cpu')
            self.device = 'cpu'
        
        # Tracking informacije
        self.tracked_cars = {}  # ID -> poslednja pozicija
        self.total_cars = set()  # Jedinstveni IDs
        self.frame_count = 0
        
        print(f"[INFO] Model učitan. Korištenje: {self.device}")
    
    def process_video(self, video_path, output_path=None, show_video=True):
        """
        Obradi video datoteku i detektira automobile.
        
        Args:
            video_path: Putanja do video datoteke
            output_path: Putanja za spremanje obrada videa (opciono)
            show_video: Prikaži video u realnom vremenu
        """
        if not os.path.exists(video_path):
            print(f"[ERROR] Video datoteka ne postoji: {video_path}")
            return None
        
        print(f"\n[INFO] Otvaranje videa: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"[ERROR] Nije moguće otvoriti video")
            return None
        
        # Dohvati informacije o videu
        fps = cap.get(cv2.CAP_PROP_FPS)
        width =480    #int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height =480   #int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[INFO] Rezolucija: {width}x{height}")
        print(f"[INFO] FPS: {fps}")
        print(f"[INFO] Ukupno frames: {total_frames}")
        
        # Setup videoWriter ako je output putanja navedena
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"[INFO] Snimam u: {output_path}")
        
        stats = {
            'total_detections': 0,
            'unique_cars': set(),
            'frames_processed': 0
        }
        
        print("\n[INFO] Počinjem sa detekcijom...\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            stats['frames_processed'] += 1
            
            # Rezicljira frame ako je premali za bolju brzinu
            # frame_resized = cv2.resize(frame, (640, 480))
            
            # Pokrenite YOLO detekciju s tracking-om
            results = self.model.track(
                frame, 
                conf=self.confidence,
                persist=True,
                verbose=False
            )
            
            # Procesiraj rezultate
            annotated_frame = self._process_results(
                frame, 
                results, 
                stats
            )
            
            # Prikazi informacije na frame-u
            info_text = f"Automobili: {len(self.tracked_cars)} | Frame: {self.frame_count}/{total_frames}"
            cv2.putText(annotated_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Spremi frame
            if out:
                out.write(annotated_frame)
            
            # Prikaži video
            if show_video:
                cv2.imshow('Car Detection - YOLOv8', annotated_frame)
                
                # Izlaz s 'q' tipkom
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n[INFO] Zaustavianje...")
                    break
            
            # Prikazi progres svaki 30. frame
            if self.frame_count % 30 == 0:
                print(f"Frame {self.frame_count}/{total_frames} | "
                      f"Detektovani automobili: {len(self.tracked_cars)}")
        
        # Čišćenje
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        # Prikazi finalnu statistiku
        self._print_statistics(stats)
        
        return stats
    
    def _process_results(self, frame, results, stats):
        """
        Procesiraj YOLO rezultate i nacrtaj na frame-u.
        """
        annotated_frame = frame.copy()
        
        if results and len(results) > 0:
            result = results[0]
            
            # Dohvati detektovane objekte
            if result.boxes is not None:
                boxes = result.boxes
                
                for i, box in enumerate(boxes):
                    # Dohvati koordinate
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Dohvati klasu i pouzdanost
                    conf = box.conf[0].item()
                    cls_id = int(box.cls[0].item())
                    
                    # Dohvati tracking ID ako postoji
                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0].item())
                        self.tracked_cars[track_id] = (x1, y1, x2, y2)
                        self.total_cars.add(track_id)
                        stats['unique_cars'].add(track_id)
                    
                    # Nacrtaj bounding box
                    color = (0, 255, 0)  # Zeleno
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Prikazi ID i pouzdanost
                    label = f"Car {track_id}: {conf:.2f}" if track_id else f"Conf: {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    stats['total_detections'] += 1
        
        return annotated_frame
    
    def _print_statistics(self, stats):
        """
        Ispiši konačnu statistiku.
        """
        print("\n" + "="*50)
        print("STATISTIKA DETEKCIJE")
        print("="*50)
        print(f"Ukupno obrađenih frames: {stats['frames_processed']}")
        print(f"Ukupno detektovanih automobila: {stats['total_detections']}")
        print(f"Jedinstvenih automobila (unique IDs): {len(stats['unique_cars'])}")
        print("="*50 + "\n")
    
    def process_multiple_videos(self, video_folder, output_folder=None):
        """
        Procesiraj sve video datoteke u mapi.
        """
        video_folder = Path(video_folder)
        
        # Potraži sve video datoteke
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(video_folder.glob(f"*{ext}"))
            video_files.extend(video_folder.glob(f"*{ext.upper()}"))
        
        if not video_files:
            print(f"[WARNING] Nema video datoteka u: {video_folder}")
            return
        
        print(f"\n[INFO] Pronašao sam {len(video_files)} video datoteka\n")
        
        all_stats = {}
        total_cars = set()
        
        for video_file in sorted(video_files):
            print(f"\n{'='*50}")
            print(f"Obrađujem: {video_file.name}")
            print(f"{'='*50}")
            
            # Ponovi tracker za novi video
            self.tracked_cars = {}
            self.frame_count = 0
            
            output_path = None
            if output_folder:
                output_folder = Path(output_folder)
                output_folder.mkdir(exist_ok=True, parents=True)
                output_path = output_folder / f"detected_{video_file.name}"
            
            stats = self.process_video(str(video_file), str(output_path), show_video=False)
            
            if stats:
                all_stats[video_file.name] = stats
                total_cars.update(stats['unique_cars'])
        
        # Finalna statistika za sve videe
        self._print_final_statistics(all_stats, total_cars)
    
    def _print_final_statistics(self, all_stats, total_cars):
        """
        Ispiši konačnu statistiku za sve videe.
        """
        print("\n" + "="*60)
        print("UKUPNA STATISTIKA - SVI VIDEI")
        print("="*60)
        
        for video_name, stats in all_stats.items():
            print(f"\n{video_name}:")
            print(f"  - Unique automobili: {len(stats['unique_cars'])}")
            print(f"  - Total detektovanja: {stats['total_detections']}")
            print(f"  - Frames: {stats['frames_processed']}")
        
        print(f"\nUKUPNO JEDINSTVENIH AUTOMOBILA: {len(total_cars)}")
        print("="*60 + "\n")


def main():
    """
    Glavna funkcija - primjer korištenja.
    """
    # Kreiraj detector
    detector = CarDetector(
        model_name='yolov8s.pt',  # Small model
        confidence=0.5,            # Prag pouzdanosti
        device=0                   # 0=GPU, 'cpu'=CPU
    )
    
    # Putanja do projekta
    project_dir = Path(__file__).parent
    
    # Opcija 1: Procesiraj jedan video s prikazom
    print("\n[MODE] Obrađujem jedan video s prikazom...\n")
    video_path = project_dir / "DayDrive1.mp4"
    
    if video_path.exists():
        stats = detector.process_video(
            str(video_path),
            output_path=None,  # Postavi putanju za sprememanje videa ako želiš
            show_video=True     # Prikaži video
        )
    else:
        print(f"[WARNING] Video ne postoji: {video_path}")
    
    # Opcija 2: Procesiraj sve videe bez prikaza (brže)
    # print("\n[MODE] Obrađujem sve videe bez prikaza...\n")
    # output_dir = project_dir / "detected_videos"
    # detector.process_multiple_videos(str(project_dir), str(output_dir))


if __name__ == "__main__":
    main()
