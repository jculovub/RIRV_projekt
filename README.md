# YOLOv8 Detekcija Automobila - Projekt

Projekt za detekciju i brojanje automobila u video datotekama koristeći YOLOv8 (Small model) i OpenCV.

## 📋 Zahtjevi

- Python 3.8+
- OpenCV
- Ultralytics YOLOv8
- NumPy
- GPU (CUDA) - preporučeno za bržu obradu (opciono)

## 🚀 Instalacija

Svi paketi su već instalirani u virtualnom okruženju:

```bash
# Ako trebate ručno instalirati:
pip install ultralytics opencv-python numpy
```

## 📁 Struktura Projekta

```
RIRV_Projekt/
├── detect_cars.py              # Detaljnoj verzija s naprednim opcijama
├── detect_cars_simple.py       # Jednostavna verzija za brzu upotrebu
├── DayDrive1.mp4              # Video datoteke za analizu
├── DayDrive2.mp4
├── NightDrive1.mp4
└── README.md                  # Ova datoteka
```

## 🎯 Korištenje

### Opcija 1: Jednostavna verzija (preporučeno za početnike)

```bash
python detect_cars_simple.py
```

**Što radi:**
- Automatski pronalazi sve .mp4 i .avi datoteke u mapi
- Koristi YOLOv8 small model za brzu detekciju
- Prikazuje video s detektiranim automobilima
- Broji jedinstvene automobile koristeći tracking
- Prikaže rezultate na kraju

**Izlaz s tipkom:** `q`

### Opcija 2: Detaljorna verzija (s više kontrole)

```bash
python detect_cars.py
```

**Što radi:**
- Naprednije opcije za konfiguraciju
- Mogućnost spremanja obrad videa
- Detaljnija statistika
- Mogućnost obrade više videa odjednom

**Modificiranje main() funkcije za različite opcije:**

```python
# Opcija 1: Jedan video s prikazom
detector.process_video(
    "DayDrive1.mp4",
    output_path="detected_DayDrive1.mp4",  # Spremi obrad video
    show_video=True
)

# Opcija 2: Svi videi bez prikaza (brže)
detector.process_multiple_videos(
    video_folder=".",
    output_folder="detected_videos"
)
```

## ⚙️ Parametri Konfiguracije

### CarDetector klasa

```python
detector = CarDetector(
    model_name='yolov8s.pt',    # 's' = small (brž, manje točan)
    confidence=0.5,              # Prag pouzdanosti (0-1)
    device=0                     # 0=GPU, 'cpu'=CPU
)

# Dostupni modeli (po veličini i brzini):
# yolov8n.pt  - Nano (najbrži, najmanje točan)
# yolov8s.pt  - Small (balans) ← PREPORUČENO
# yolov8m.pt  - Medium
# yolov8l.pt  - Large
# yolov8x.pt  - Extra Large (najsporiji, najprecizniji)
```

### Prilagodba za performanse

```python
# Za brži rad (preskačite frame-ove):
results = model.track(frame, conf=confidence, persist=True, 
                     iou=0.5,  # IoU prag (niži = brže)
                     verbose=False)

# Za GPU - osigurajte da je CUDA dostupan
device = 0  # GPU device

# Za CPU
device = 'cpu'
```

## 📊 Što Skripta Radi?

### Proces Detekcije

1. **Učitava video datoteku** - čita sve frame-ove
2. **Pokrenute YOLOv8s model** - detektuje objekte u svakom frame-u
3. **Aktivira Tracking** - prati automobil kroz frame-ove (assign ID)
4. **Broji Jedinstvene** - sprema sve detecovane ID-eve
5. **Nacrtava Rezultate** - prikazuje bounding box i ID
6. **Sprema Video** (opciono) - čuva obrad video sa detektiranim automobilima
7. **Ispisuje Statistiku** - prikazuje konačne rezultate

### Output Informacije

```
========================================
STATISTIKA DETEKCIJE
========================================
Ukupno obrađenih frames: 1200
Ukupno detektovanih automobila: 3847
Jedinstvenih automobila (unique IDs): 42
========================================
```

## 🎓 Uključene Tehnologije

### YOLOv8 (Ultralytics)
- **Detekcija**: Pronalazi automobile u svakom frame-u
- **Tracking**: Prati automobile kroz frame-ove s unique ID
- **Osmotravanje**: Koristi se najefikasniji small model (yolov8s)

### OpenCV
- Čita video datoteke
- Crta bounding box i text na frame-ove
- Prikazuje video u realnom vremenu
- Sprema obrad video datoteke

### NumPy
- Obrada numeričkih podataka
- Rad s koordinatama i poljima

## 💡 Best Practices

### Za Bržu Obradu:
```python
# 1. Koristi GPU (device=0) umjesto CPU
detector = CarDetector(device=0)

# 2. Koristi manji model (yolov8s ili yolov8n)
model_name='yolov8s.pt'

# 3. Povećaj prag pouzdanosti (manje detektovanja = brže)
confidence=0.6

# 4. Ne prikazuj video (show_video=False)
stats = detector.process_video(video_path, show_video=False)
```

### Za Točniju Detekciju:
```python
# 1. Koristi veći model (yolov8m, yolov8l, yolov8x)
# 2. Sniži prag pouzdanosti (više detektovanja)
confidence=0.3

# 3. Koristi viši IoU prag
iou=0.7
```

## 🔧 Rješavanje Problema

### Greška: "CUDA is not available"
- Skriptu će raditi na CPU-u, ali sporije
- Za GPU: instalirajte NVIDIA CUDA toolkit

### Video se ne otvara
- Provjerite putanju do video datoteke
- Providjerite da format video datoteke (mp4, avi, mov)
- Test: `python -c "import cv2; print(cv2.__version__)"`

### Premala detektovanja
- Snižite prag pouzdanosti: `confidence=0.3`
- Koristite veći model: `yolov8m.pt` ili `yolov8l.pt`

### Previše detektovanja (false positives)
- Povecajte prag pouzdanosti: `confidence=0.7`
- Koristite manji model: `yolov8n.pt`

## 📈 Primjeri Rezultata

```
DayDrive1.mp4:
  - Unique automobili: 24
  - Total detektovanja: 1203
  - Frames: 900

DayDrive2.mp4:
  - Unique automobili: 31
  - Total detektovanja: 2156
  - Frames: 1200

NightDrive1.mp4:
  - Unique automobili: 18
  - Total detektovanja: 945
  - Frames: 650

UKUPNO JEDINSTVENIH AUTOMOBILA: 73
```

## 🔗 Legalni Resursi

- **YOLOv8 Dokumentacija**: https://docs.ultralytics.com/models/yolov8/
- **Tracking Mode**: https://docs.ultralytics.com/modes/track/
- **Detection Task**: https://docs.ultralytics.com/tasks/detect/
- **GitHub Repository**: https://github.com/ultralytics/ultralytics

## 📝 Napomene

- Prva pokretanja trebat će preuzeti YOLOv8 model (~40MB za small model)
- Tracking ID se resetira za svaki novi video
- Brojanje je temeljeno na unique tracking ID-ovima
- Za točnije rezultate, koristite videe s boljom rezolucijom

## 👨‍💻 Autor

Projekt za detekciju automobila koristeći YOLOv8 i OpenCV.

---

**Zadnje ažuriranje**: 2026-04-20
