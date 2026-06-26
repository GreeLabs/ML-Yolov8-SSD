import cv2
import numpy as np
import os
import pandas as pd
from ai_engine import VehicleDetector

# ==========================================
# KONFIGURASI VIDEO & MANUAL COUNT
# ==========================================
# Isi bagian manual count ini sesuai dengan data aktual/pengamatan manusia
# Format: "Nama Video": {"Manual Mobil": X, "Manual Truk": Y, "Manual Motor": Z}
# Karena kelas YOLO kita:
# - Golongan II = Motor
# - Golongan IVA, IVB = Mobil Penumpang
# - Golongan VB = Truk/Bus
VIDEO_CONFIGS = {
    "Testing1.mp4": {
        "path": "VideoTesting/Testing Cars CCTV Morning To Evening.mp4",
        "manual_counts": {
            "Motorcycle": 15,
            "Car": 45,
            "Truck": 10
        },
        "lines": {
            "Line_In": ((534, 720), (90, 635)),
            "Line_Out": ((1185, 338), (1229, 408))
        },
        "type": "mobil_truk" # Fokus deteksi
    },
    "Testing2.mp4": {
        "path": "VideoTesting/Testing Motocycle Afternoon to Evening.mp4",
        "manual_counts": {
            "Motorcycle": 60,
            "Car": 5,
            "Truck": 0
        },
        "lines": {
            "garis_motor": ((980, 400), (0, 400))
        },
        "type": "motor" # Fokus deteksi
    }
}

OUTPUT_DIR = "eval_results"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def create_sidebar_frame(frame, frame_idx, counts):
    """
    Menambahkan panel informasi di sebelah kanan frame (Sidebar)
    """
    h, w = frame.shape[:2]
    sidebar_w = 300
    
    # Buat kanvas baru yang lebih lebar
    new_w = w + sidebar_w
    canvas = np.zeros((h, new_w, 3), dtype=np.uint8)
    
    # Copy original frame ke kanvas
    canvas[0:h, 0:w] = frame
    
    # Buat warna background untuk sidebar (Abu-abu gelap)
    canvas[:, w:] = (40, 40, 40)
    
    # Tambahkan Teks ke Sidebar
    x_offset = w + 20
    y_offset = 50
    
    # Title
    cv2.putText(canvas, "DETECTION INFO", (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    y_offset += 40
    
    # Frame info
    cv2.putText(canvas, f"Frame: {frame_idx}", (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    y_offset += 40
    
    cv2.line(canvas, (x_offset, y_offset-20), (x_offset+260, y_offset-20), (100, 100, 100), 1)
    
    # Hitung Rekap
    motor = counts.get("Golongan II", 0)
    car = counts.get("Golongan IVA", 0) + counts.get("Golongan IVB", 0)
    truck = counts.get("Golongan VB", 0)
    total = motor + car + truck
    
    # List counts
    stats = [
        ("Golongan II (Motor)", motor, (255, 100, 0)),
        ("Golongan IV (Car)", car, (0, 255, 0)),
        ("Golongan VB (Truck)", truck, (0, 0, 255))
    ]
    
    for label, count, color in stats:
        cv2.putText(canvas, f"{label}: {count}", (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_offset += 35
        
    cv2.line(canvas, (x_offset, y_offset-10), (x_offset+260, y_offset-10), (100, 100, 100), 1)
    y_offset += 20
    
    # Total
    cv2.putText(canvas, f"TOTAL: {total}", (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return canvas

def main():
    print("="*50)
    print("RUNNING VEHICLE COUNTING EVALUATION")
    print("="*50)
    
    report_data_video = []
    report_data_vehicle = []
    
    for vid_name, config in VIDEO_CONFIGS.items():
        vid_path = config["path"]
        if not os.path.exists(vid_path):
            print(f"⚠️ SKIPPING {vid_name}: File tidak ditemukan di {vid_path}")
            continue
            
        print(f"\n🎥 Memproses {vid_name}...")
        
        # Inisialisasi Detektor dengan garis khusus video ini
        detector = VehicleDetector(lines_config=config["lines"])
        
        # Atur agar SSD tidak dilewati jika ingin akurasi evaluasi maksimal,
        # atau biarkan bawaannya (Skip interval)
        detector.clahe_mode = "auto" 
        
        cap = cv2.VideoCapture(vid_path)
        
        # Menyimpan total kendaraan pada frame sebelumnya untuk deteksi perubahan
        prev_total = 0
        frame_idx = 0
        saved_image_count = 0
        
        allowed_cls = None
        if config["type"] == "motor":
            allowed_cls = ["Golongan II"]
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            
            # Sesuaikan resolusi ke standar seperti di app.py
            # agar posisi garis counting (yang dibuat untuk 1280x720) cocok
            frame = cv2.resize(frame, (1280, 720))
            
            # Deteksi
            proc_frame, counts, _ = detector.detect_objects(frame, allowed_classes=allowed_cls)
            
            # Hitung total sekarang
            motor = counts.get("Golongan II", 0)
            car = counts.get("Golongan IVA", 0) + counts.get("Golongan IVB", 0)
            truck = counts.get("Golongan VB", 0)
            current_total = motor + car + truck
            
            # Jika ada kendaraan yang melintas (Total bertambah)
            if current_total > prev_total:
                print(f"   ➔ [Frame {frame_idx}] Kendaraan melintas! Total: {current_total}")
                
                # Simpan gambar HANYA maksimum 3 kejadian agar tidak memenuhi disk
                if saved_image_count < 3:
                    # Buat panel samping
                    export_frame = create_sidebar_frame(proc_frame, frame_idx, counts)
                    
                    # Simpan
                    save_path = os.path.join(OUTPUT_DIR, f"crossing_{vid_name}_f{frame_idx}.jpg")
                    cv2.imwrite(save_path, export_frame)
                    print(f"      📸 Tersimpan: {save_path}")
                    saved_image_count += 1
                    
                prev_total = current_total
                
        cap.release()
        
        # --- PERHITUNGAN ERROR & AKURASI ---
        m_counts = config["manual_counts"]
        sys_counts = {
            "Motorcycle": motor,
            "Car": car,
            "Truck": truck
        }
        
        m_total = sum(m_counts.values())
        sys_total = sum(sys_counts.values())
        
        # Hitung Error Absolute (Keseluruhan per Video)
        abs_error_total = abs(sys_total - m_total)
        acc_total = max(0, 100 - (abs_error_total / max(1, m_total) * 100))
        
        report_data_video.append({
            "Video": vid_name,
            "Manual Count": m_total,
            "System Count": sys_total,
            "Error": abs_error_total,
            "Accuracy": f"{acc_total:.2f}%"
        })
        
        for v_type in ["Motorcycle", "Car", "Truck"]:
            # Jika video fokus mobil_truk dan kelas motor = 0 (manual), skip
            # agar data tidak kotor (atau bisa ditampilkan semua sesuai kebutuhan)
            if m_counts[v_type] == 0 and sys_counts[v_type] == 0:
                continue
                
            abs_err = abs(sys_counts[v_type] - m_counts[v_type])
            report_data_vehicle.append({
                "Video": vid_name,
                "Vehicle Type": v_type,
                "Manual": m_counts[v_type],
                "Detected": sys_counts[v_type],
                "Error": abs_err
            })
            
    # Print Hasil Video Keseluruhan
    df_video = pd.DataFrame(report_data_video)
    print("\n\n" + "="*50)
    print("LAPORAN EVALUASI PER VIDEO")
    print("="*50)
    if not df_video.empty:
        print(df_video.to_string(index=False))
        df_video.to_csv(os.path.join(OUTPUT_DIR, "report_video.csv"), index=False)
    
    # Print Hasil Per Tipe Kendaraan
    df_vehicle = pd.DataFrame(report_data_vehicle)
    print("\n\n" + "="*50)
    print("LAPORAN EVALUASI PER TIPE KENDARAAN")
    print("="*50)
    if not df_vehicle.empty:
        print(df_vehicle.to_string(index=False))
        df_vehicle.to_csv(os.path.join(OUTPUT_DIR, "report_vehicle.csv"), index=False)
        
    print("\n✅ Evaluasi Selesai! CSV dan Gambar disimpan di folder 'eval_results'")

if __name__ == "__main__":
    main()
