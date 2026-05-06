# 🧮 YOLO Object Counting - Deteksi & Hitung Arah Gerak Orang

Proyek ini menggunakan **YOLOv8** (Ultralytics) untuk mendeteksi dan melacak orang dalam video, lalu menghitung jumlah orang yang bergerak ke **kiri** dan ke **kanan**. Cocok untuk monitoring lalu lintas pejalan kaki, analisis toko, atau penelitian pergerakan.

## 🎥 Sumber Video Demo

Video contoh yang digunakan dalam proyek ini diambil dari kanal YouTube **Cool Motion**, berjudul *"People Walking Past the Camera - Free Stock Footage For Commercial Projects"*.

[![Link Video Demo](https://img.youtube.com/vi/3FXUw98rrUY/0.jpg)](https://www.youtube.com/watch?v=3FXUw98rrUY)

Video ini gratis untuk digunakan dalam proyek komersial, sehingga cocok untuk keperluan pengujian dan demonstrasi.

## ✨ Fitur
- Deteksi orang secara real-time menggunakan YOLOv8 pretrained (tidak perlu dataset sendiri).
- Pelacakan objek dengan ID unik (tracking) untuk membedakan setiap orang.
- Penghitungan arah gerak: **kiri** atau **kanan** (berdasarkan perubahan posisi X).
- Input video dari file (folder `vid_raw/`) atau bisa diubah ke webcam.
- Tampilan OpenCV dengan angka hitung di pojok kiri layar.

## 🗂️ Struktur Folder
yolo_object_counter/
├── app.py # Script utama
├── vid_raw/ # Tempat meletakkan file video (.mp4, .avi, dll)
│ └── contoh_video.mp4
├── README.md
└── requirements.txt (opsional)


## 🚀 Cara Menjalankan

### 1. Clone repository atau buat folder proyek
```bash
git clone https://github.com/username/yolo-object-counter.git
cd yolo-object-counter
```

### 2. Buat folder video
```bash
mkdir vid_raw
```

### 3. Install dependencies
```bash
pip install ultralytics opencv-python
```

### 4. Jalankan script
```bash
python app.py
```