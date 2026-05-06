import cv2
import os
from ultralytics import YOLO

# 1. CARI FILE VIDEO DI FOLDER vid_raw
folder_video = "vid_raw"
if not os.path.exists(folder_video):
    print(f"Folder '{folder_video}' tidak ditemukan. Buat folder tersebut dan masukkan video.")
    exit()

# Ambil semua file video (ekstensi umum)
extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv')
video_files = [f for f in os.listdir(folder_video) if f.lower().endswith(extensions)]

if len(video_files) == 0:
    print(f"Tidak ada file video di folder '{folder_video}'.")
    exit()

# Tampilkan pilihan
print("Video yang tersedia:")
for i, f in enumerate(video_files):
    print(f"{i+1}. {f}")

if len(video_files) == 1:
    chosen = video_files[0]
    print(f"Hanya satu video, otomatis memilih: {chosen}")
else:
    pilihan = input(f"Pilih nomor video (1-{len(video_files)}): ")
    try:
        idx = int(pilihan) - 1
        chosen = video_files[idx]
    except:
        print("Input tidak valid. Mengambil video pertama.")
        chosen = video_files[0]

video_path = os.path.join(folder_video, chosen)
print(f"Memproses video: {video_path}")

# 2. BUKA VIDEO
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Tidak bisa membuka video.")
    exit()

# Ambil properti video
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 3. INISIALISASI MODEL YOLO
model = YOLO("yolov8n.pt")   # akan otomatis download jika belum ada

# 4. VARIABEL TRACKING DAN COUNTING
track_history = {}    # {track_id: prev_x}
direction_count = {}  # {track_id: 'left'/'right'} agar tidak double count
count_left = 0
count_right = 0

# Parameter untuk visualisasi garis (opsional, jika ingin garis imajiner)
# Bisa diaktifkan untuk menunjukkan batas area counting.
show_line = True
line_x = width // 2   # garis vertikal di tengah (optional)

# 5. LOOP PEMROSESAN VIDEO
print("Memproses video... Tekan 'q' untuk berhenti lebih awal.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi dan tracking
    results = model.track(frame, persist=True, verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xywh.cpu().numpy()   # [x_center, y_center, w, h]
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        centers_x = boxes[:, 0]   # posisi x tengah bounding box

        for i, tid in enumerate(track_ids):
            # Filter hanya orang (class 0)
            if classes[i] != 0:
                continue

            curr_x = centers_x[i]

            # ID baru pertama kali terlihat
            if tid not in track_history:
                track_history[tid] = curr_x
                direction_count[tid] = None
                continue

            prev_x = track_history[tid]

            # Jika arah belum ditentukan, hitung perbedaan posisi x
            if direction_count[tid] is None:
                # Tentukan threshold minimal untuk menghindari noise (misal 5 pixel)
                if curr_x - prev_x > 5:
                    count_right += 1
                    direction_count[tid] = "right"
                elif prev_x - curr_x > 5:
                    count_left += 1
                    direction_count[tid] = "left"
                # Jika perubahan kecil (<5), tunggu frame berikutnya

            # Update posisi terakhir
            track_history[tid] = curr_x

    # 6. GAMBAR INFORMASI PADA FRAME
    # Opsional: gambar garis vertikal untuk referensi
    if show_line:
        cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 255), 2)
        cv2.putText(frame, "GARIS REFERENSI", (line_x+5, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Tampilkan count kiri dan kanan di pojok kiri atas
    cv2.putText(frame, f"Ke KIRI  : {count_left}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Ke KANAN : {count_right}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    # Tampilkan jumlah objek yang sedang dilacak (opsional)
    cv2.putText(frame, f"Tracked IDs: {len(track_history)}", (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Tampilkan frame
    cv2.imshow("Directional Counting - Orang (Kiri/Kanan)", frame)

    # Tekan 'q' untuk keluar lebih awal
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 7. SELESAI
cap.release()
cv2.destroyAllWindows()
print(f"\nSelesai. Hasil akhir:")
print(f"Orang bergerak ke KIRI  : {count_left}")
print(f"Orang bergerak ke KANAN : {count_right}")