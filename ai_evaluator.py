import os
import cv2
import glob
import numpy as np
import time
import random

class ModelEvaluator:
    def __init__(self, detector_instance, images_path, labels_path):
        self.detector = detector_instance
        self.images_path = images_path
        self.labels_path = labels_path
        self.classes = ['Golongan II', 'Golongan IVA', 'Golongan IVB', 'Golongan VB']
        self.debug_dir = "static/debug_results"
        if not os.path.exists(self.debug_dir): os.makedirs(self.debug_dir)

    # --- [HELPER] GET GROUND TRUTH (TETAP SAMA) ---
    def get_ground_truth(self, filename, img_w, img_h):
        label_file = os.path.join(self.labels_path, filename.rsplit('.', 1)[0] + '.txt')
        boxes = []
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                for line in f.readlines():
                    data = line.strip().split()
                    if len(data) >= 5:
                        cls_id = int(data[0])
                        cx, cy, w, h = map(float, data[1:5])
                        x1 = int((cx - w/2) * img_w)
                        y1 = int((cy - h/2) * img_h)
                        x2 = int((cx + w/2) * img_w)
                        y2 = int((cy + h/2) * img_h)
                        boxes.append({'class_id': cls_id, 'box': [x1, y1, x2, y2], 'matched': False})
        return boxes

    # --- [HELPER] IOU (TETAP SAMA) ---
    def compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def save_debug_image(self, frame, gt_boxes, preds, img_name, model_type):
        """Fungsi menggambar kotak GT (Hijau) vs Prediksi (Merah/Biru)"""
        debug_img = frame.copy()
        
        # 1. Gambar Ground Truth (HIJAU)
        for gt in gt_boxes:
            x1, y1, x2, y2 = gt['box']
            cls_name = self.classes[gt['class_id']] if gt['class_id'] < len(self.classes) else str(gt['class_id'])
            
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(debug_img, f"GT: {cls_name}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 2. Gambar Prediksi (Warna Warni sesuai Model)
        color = (0, 0, 255) # Default Merah
        if model_type == 'yolov8': color = (255, 0, 255) # Ungu
        elif model_type == 'ensemble': color = (0, 255, 255) # Kuning
        
        for pred in preds:
            x1, y1, x2, y2 = pred['box']
            cls_id = pred['class_id']
            score = pred['score']
            cls_name = self.classes[cls_id] if cls_id < len(self.classes) else str(cls_id)
            
            # Geser teks sedikit agar tidak menumpuk dengan GT
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(debug_img, f"{cls_name} {score:.2f}", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Simpan Gambar
        save_path = os.path.join(self.debug_dir, f"{model_type}_{img_name}")
        cv2.imwrite(save_path, debug_img)
        print(f"📸 Debug image saved: {save_path}")
        
    # --- [MODIFIKASI] RUN EVALUATION ---
    # Tambahkan parameter 'specific_files' agar kita bisa lock datasetnya

    # --- [MODIFIKASI] RUN EVALUATION ---
    # Parameter 'samples' dihapus karena kita ingin memproses semua gambar
    def run(self, model_type='ensemble', conf_thresh=0.5, specific_files=None, save_all_debug=False, progress_callback=None):
        if specific_files:
            image_files = specific_files
        else:
            # Ambil semua gambar tanpa diacak
            image_files = sorted(glob.glob(os.path.join(self.images_path, "*.jpg")))
        
        total_files = len(image_files)
        print(f"📁 Memproses seluruh {total_files} gambar untuk evaluasi...")
        
        tp, fp, fn = 0, 0, 0
        total_time = 0
        
        num_classes = len(self.classes)
        bg_idx = num_classes
        confusion_matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

        for idx, img_path in enumerate(image_files):
            if progress_callback and idx % 10 == 0:
                progress_callback(idx, total_files, model_type)
                
            prev_fp = fp
            prev_fn = fn
            
            img_name = os.path.basename(img_path)
            frame = cv2.imread(img_path)
            if frame is None: continue
            
            h, w = frame.shape[:2]

            # 1. Get Ground Truth
            gt_boxes = self.get_ground_truth(img_name, w, h)
            
            # 2. Get Prediction
            start_t = time.time()
            preds = self.detector.predict_raw(frame, model_type=model_type)
            total_time += (time.time() - start_t)
            
            # Filter Confidence
            preds = [p for p in preds if p['score'] >= conf_thresh]
            
            # Debug image saving moved to after matching logic

            # 3. Matching Logic
            for pred in preds:
                p_box = pred['box']
                p_cls = pred['class_id']
                best_iou = 0
                best_gt_idx = -1
                
                for i, gt in enumerate(gt_boxes):
                    iou = self.compute_iou(p_box, gt['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i
                
                if best_iou >= 0.5:
                    if best_gt_idx != -1:
                        gt_cls = gt_boxes[best_gt_idx]['class_id']
                        r = gt_cls if gt_cls < num_classes else bg_idx
                        c = p_cls if p_cls < num_classes else bg_idx
                        
                        if gt_cls == p_cls:
                            if not gt_boxes[best_gt_idx]['matched']:
                                tp += 1
                                gt_boxes[best_gt_idx]['matched'] = True
                                confusion_matrix[r][c] += 1
                            else:
                                fp += 1 
                                confusion_matrix[bg_idx][c] += 1
                        else:
                            fp += 1
                            confusion_matrix[r][c] += 1
                else:
                    fp += 1
                    if p_cls < num_classes:
                        confusion_matrix[bg_idx][p_cls] += 1

            for gt in gt_boxes:
                if not gt['matched']:
                    fn += 1
                    gt_cls = gt['class_id']
                    if gt_cls < num_classes:
                        confusion_matrix[gt_cls][bg_idx] += 1

            # --- DEBUGGING VISUAL ---
            has_errors = (fp > prev_fp) or (fn > prev_fn)
            if save_all_debug or has_errors:
                self.save_debug_image(frame, gt_boxes, preds, img_name, model_type)
            # ------------------------

        # Mencegah division by zero
        epsilon = 1e-6
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1 = 2 * (precision * recall) / (precision + recall + epsilon)
        accuracy = tp / (tp + fp + fn + epsilon) * 100 
        fps = len(image_files) / (total_time + epsilon)

        return {
            "accuracy": round(accuracy, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "fps": round(fps, 1),
            "map50": round((precision + recall) / 2 * 100, 2),
            "total_tp": tp,
            "total_fp": fp,
            "total_fn": fn,
            "confusionMatrix": confusion_matrix.tolist()
        }
    
    # --- [BARU] FUNGSI KHUSUS RECOVERY RATE ---
    def calculate_recovery_metrics(self, image_files, conf_thresh=0.5):
        """
        Menghitung berapa banyak objek yang GAGAL dideteksi YOLO,
        tapi BERHASIL dideteksi SSD.
        """
        yolo_missed_total = 0
        ssd_recovered_count = 0
        
        details = [] # Untuk log detail (filename, class)

        for img_path in image_files:
            img_name = os.path.basename(img_path)
            frame = cv2.imread(img_path)
            if frame is None: continue
            h, w = frame.shape[:2]

            # 1. Ambil Ground Truth
            gt_boxes = self.get_ground_truth(img_name, w, h)
            if not gt_boxes: continue

            # 2. Dapatkan Prediksi YOLO & SSD
            yolo_preds = self.detector.predict_raw(frame, 'yolov8')
            ssd_preds = self.detector.predict_raw(frame, 'ssd')
            
            # Filter Threshold
            yolo_preds = [p for p in yolo_preds if p['score'] >= conf_thresh]
            ssd_preds = [p for p in ssd_preds if p['score'] >= conf_thresh]

            # 3. Cek Mana yang DILEWATKAN YOLO (False Negatives YOLO)
            # Kita tandai GT yang sudah match dengan YOLO
            for gt in gt_boxes:
                gt['found_by_yolo'] = False
                for yp in yolo_preds:
                    if self.compute_iou(gt['box'], yp['box']) >= 0.5 and gt['class_id'] == yp['class_id']:
                        gt['found_by_yolo'] = True
                        break
            
            # 4. Ambil GT yang TIDAK ditemukan YOLO
            missed_by_yolo = [gt for gt in gt_boxes if not gt['found_by_yolo']]
            yolo_missed_total += len(missed_by_yolo)

            # 5. Cek apakah SSD menemukannya? (Recovery)
            for missed_gt in missed_by_yolo:
                recovered = False
                for sp in ssd_preds:
                    if self.compute_iou(missed_gt['box'], sp['box']) >= 0.5 and missed_gt['class_id'] == sp['class_id']:
                        recovered = True
                        break
                
                if recovered:
                    ssd_recovered_count += 1
                    cls_name = self.classes[missed_gt['class_id']]
                    details.append(f"{img_name}: {cls_name}")

        # Hitung Rate
        recovery_rate = 0
        if yolo_missed_total > 0:
            recovery_rate = (ssd_recovered_count / yolo_missed_total) * 100
            
        return {
            "yolo_missed": yolo_missed_total,
            "ssd_recovered": ssd_recovered_count,
            "rate": round(recovery_rate, 2),
            "details": details[:5] # Kirim 5 sampel recovery buat bukti
        }