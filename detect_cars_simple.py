"""
Jednostavna verzija za brzu detekciju automobila s YOLOv8s.
"""

import cv2
from ultralytics import YOLO
from pathlib import Path

def detect_cars_simple(video_path, model='yolov8s.pt', confidence=0.5, device=0):
    """
    Brza detekcija automobila u videu.
    
    Args:
        video_path: Putanja do video datoteke
        model: YOLO model ('yolov8s.pt' = small model)
        confidence: Prag pouzdanosti (0-1)
        device: 0 za GPU, 'cpu' za CPU
    """
    
    print(f"[INFO] Učitavanje modela: {model}...")
    model_loaded = YOLO(model)
    
    # Pokušaj GPU, inače koristi CPU
    try:
        import torch
        if torch.cuda.is_available():
            print("[INFO] GPU je dostupan - korištenje GPU-a")
            model_loaded.to(0)
        else:
            print("[INFO] GPU nije dostupan - korištenje CPU-a")
            model_loaded.to('cpu')
    except Exception as e:
        print(f"[WARNING] Greška pri postavljanju device-a: {e}")
        print("[INFO] Korištenje CPU-a")
        model_loaded.to('cpu')
    
    model = model_loaded
    
    print(f"[INFO] Otvaranje videa: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"[INFO] Rezolucija: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    tracked_ids = set()
    frame_count = 0
    
    print("[INFO] Započinjem detekciju...\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detektuj i tracking
        results = model.track(frame, conf=confidence, persist=True, verbose=False)
        
        # Nacrtaj rezultate
        annotated = results[0].plot()
        
        # Broji unique automobila
        if results and results[0].boxes and results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy()
            tracked_ids.update(ids.astype(int))
        
        # Prikazi info
        info = f"Frame: {frame_count}/{total_frames} | Unique Cars: {len(tracked_ids)}"
        cv2.putText(annotated, info, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('YOLOv8 - Car Detection', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        if frame_count % 50 == 0:
            print(f"Frame {frame_count}/{total_frames} - Detektovani automobili: {len(tracked_ids)}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*50}")
    print(f"✓ Obrada gotova!")
    print(f"{'='*50}")
    print(f"Ukupno jedinstvenih automobila: {len(tracked_ids)}")
    print(f"{'='*50}\n")
    
    return len(tracked_ids)


if __name__ == "__main__":
    # Pronađi videe u trenutnoj mapi
    project_dir = Path(__file__).parent
    videos = list(project_dir.glob("*.mp4")) + list(project_dir.glob("*.avi"))
    
    if not videos:
        print("[ERROR] Nema video datoteka u mapi")
    else:
        print(f"[INFO] Pronašao sam {len(videos)} video datoteka(e)\n")
        
        for video in sorted(videos):
            print(f"\nObrada: {video.name}")
            detect_cars_simple(str(video), model='yolov8s.pt', confidence=0.5, device=0)
