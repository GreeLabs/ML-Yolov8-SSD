import cv2
import numpy as np
import time
import sqlite3
import os
from datetime import datetime
from ultralytics import YOLO
import onnxruntime as ort

# ==========================================
# KONFIGURASI UMUM
# ==========================================
SSD_SKIP_INTERVAL = 3
YOLO_CONF = 0.45      
SSD_CONF = 0.40
ENSEMBLE_IOU_THRESH = 0.5  # Ambang batas IoU untuk menganggap 2 kotak itu objek yang sama

# ==========================================
# DATABASE HELPER 
# ==========================================
def init_db():
    conn = sqlite3.connect('laporan_kendaraan.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detail_kendaraan (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        waktu_melintas TEXT,
        jenis_kendaraan TEXT,
        track_id INTEGER,
        video_source TEXT
    )''')
    conn.commit()
    conn.close()

def save_to_db(vtype, tid, source="System"):
    try:
        conn = sqlite3.connect('laporan_kendaraan.db')
        conn.cursor().execute(
            'INSERT INTO detail_kendaraan (waktu_melintas, jenis_kendaraan, track_id, video_source) VALUES (?, ?, ?, ?)',
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), vtype, int(tid), str(source))
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"❌ DB Error: {e}")

# ==========================================
# GEOMETRY UTILS
# ==========================================
def ccw(A, B, C):
    return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

def intersect(A, B, C, D):
    return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

def get_line_side(p, line_start, line_end):
    return (line_end[0] - line_start[0]) * (p[1] - line_start[1]) - \
           (line_end[1] - line_start[1]) * (p[0] - line_start[0])

def calculate_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    iou = interArea / float(box1Area + box2Area - interArea + 1e-6)
    return iou

# ==========================================
# IMAGE ENHANCEMENT UTILS
# ==========================================
def dcp_dehaze(frame, w=15, omega=0.95, t0=0.1):
    I = frame.astype('float64') / 255.0

    min_img = np.min(I, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w, w))
    dark_channel = cv2.erode(min_img, kernel)

    num_pixels = dark_channel.size
    # FIX: Mengganti math.floor dengan integer division agar tidak perlu import math
    num_brightest = int(max(num_pixels // 1000, 1))
    indices = np.argsort(dark_channel.ravel())[-num_brightest:]
    
    A = np.zeros(3)
    for i in range(3):
        channel = I[:, :, i].ravel()
        A[i] = np.max(channel[indices])

    transmission = 1 - omega * cv2.erode(np.min(I / A, axis=2), kernel)
    transmission = np.maximum(transmission, t0)
    
    transmission_map = np.empty_like(I)
    for i in range(3):
        transmission_map[:, :, i] = transmission

    J = (I - A) / transmission_map + A
    J = np.clip(J, 0, 1) * 255.0
    return J.astype('uint8')

_GAMMA = 0.8
_INV_GAMMA = 1.0 / _GAMMA
_GAMMA_LUT = np.array([((i / 255.0) ** _INV_GAMMA) * 255 for i in range(256)]).astype("uint8")
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))

def enhance_night_glare_clahe(frame, mode="auto", brightness_threshold=80):
    if mode == "off":
        return frame
    
    if mode == "auto":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        if avg_brightness > brightness_threshold:
            return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    cl = _CLAHE.apply(l)
    
    limg = cv2.merge((cl,a,b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    return cv2.LUT(final, _GAMMA_LUT)

# ==========================================
# CLASS: SIMPLE IOU TRACKER
# ==========================================
class SimpleTracker:
    def __init__(self, max_lost=10, iou_threshold=0.3):
        self.next_id = 1
        self.tracks = {}
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold

    def update(self, detections):
        updated_tracks = []
        
        if not self.tracks:
            for det in detections:
                self.tracks[self.next_id] = {
                    'box': det['box'], 
                    'class_id': det['class_id'], 
                    'lost': 0
                }
                updated_tracks.append(det['box'] + [self.next_id, det['class_id']])
                self.next_id += 1
            return updated_tracks

        track_ids = list(self.tracks.keys())
        used_detections = set()
        used_tracks = set()
        
        matches = []
        for tid in track_ids:
            track_box = self.tracks[tid]['box']
            best_iou = 0
            best_det_idx = -1
            
            for i, det in enumerate(detections):
                if i in used_detections: continue
                if det['class_id'] != self.tracks[tid]['class_id']: continue 

                iou = calculate_iou(track_box, det['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = i
            
            if best_iou > self.iou_threshold and best_det_idx != -1:
                matches.append((tid, best_det_idx))
                used_detections.add(best_det_idx)
                used_tracks.add(tid)

        for tid, det_idx in matches:
            det = detections[det_idx]
            self.tracks[tid]['box'] = det['box']
            self.tracks[tid]['lost'] = 0 
            updated_tracks.append(det['box'] + [tid, det['class_id']])

        for i, det in enumerate(detections):
            if i not in used_detections:
                self.tracks[self.next_id] = {
                    'box': det['box'], 
                    'class_id': det['class_id'], 
                    'lost': 0
                }
                updated_tracks.append(det['box'] + [self.next_id, det['class_id']])
                self.next_id += 1

        clean_tracks = {}
        for tid, info in self.tracks.items():
            if tid not in used_tracks:
                info['lost'] += 1
            
            if info['lost'] < self.max_lost:
                clean_tracks[tid] = info
        
        self.tracks = clean_tracks
        return updated_tracks
    
# ==========================================
# LOGIKA CONFIDENCE-AWARE ENSEMBLE
# ==========================================
def confidence_aware_fusion(yolo_preds, ssd_preds, iou_thresh=0.5):
    final_boxes = []
    used_ssd_indices = set()

    for y_pred in yolo_preds:
        y_box = y_pred['box']
        y_cls = y_pred['class_id']
        y_score = y_pred['score']
        
        matched_ssd_idx = -1
        best_iou = 0
        
        for i, s_pred in enumerate(ssd_preds):
            if i in used_ssd_indices: continue
            if s_pred['class_id'] != y_cls: continue 
            
            iou = calculate_iou(y_box, s_pred['box'])
            if iou > best_iou:
                best_iou = iou
                matched_ssd_idx = i
        
        if best_iou > iou_thresh and matched_ssd_idx != -1:
            s_pred = ssd_preds[matched_ssd_idx]
            new_x1 = (y_box[0] * 0.6) + (s_pred['box'][0] * 0.4)
            new_y1 = (y_box[1] * 0.6) + (s_pred['box'][1] * 0.4)
            new_x2 = (y_box[2] * 0.6) + (s_pred['box'][2] * 0.4)
            new_y2 = (y_box[3] * 0.6) + (s_pred['box'][3] * 0.4)
            
            new_score = max(y_score, s_pred['score']) + 0.05 
            new_score = min(0.99, new_score)
            
            final_boxes.append({
                'box': [new_x1, new_y1, new_x2, new_y2],
                'score': new_score,
                'class_id': y_cls
            })
            used_ssd_indices.add(matched_ssd_idx)
            
        else:
            final_boxes.append(y_pred)

    for i, s_pred in enumerate(ssd_preds):
        if i not in used_ssd_indices:
            if s_pred['score'] > 0.60: 
                final_boxes.append(s_pred)
            
    return final_boxes

# ==========================================
# CLASS: SSD DETECTOR
# ==========================================
class SSDDetector:
    def __init__(self, model_path):
        self.session = None
        if not os.path.exists(model_path):
            print(f"⚠️ SSD Model NOT FOUND at: {model_path}")
            return
            
        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = ['detection_boxes', 'detection_scores', 'detection_classes']
            print(f"✅ SSD Loaded: {model_path}")
        except Exception as e:
            print(f"⚠️ Gagal Load SSD ({model_path}): {e}")
            self.session = None

    def detect(self, frame):
        if self.session is None: return [], [], []
        
        target_size = (640, 640) 
        input_img = cv2.resize(frame, target_size)
        input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
        input_img = input_img.astype(np.uint8)
        input_tensor = np.expand_dims(input_img, axis=0)

        try:
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        except Exception as e:
            return [], [], []
        
        raw_boxes = outputs[0][0]
        raw_scores = outputs[1][0]
        raw_classes = outputs[2][0]

        boxes, scores, labels = [], [], []
        
        for i in range(len(raw_scores)):
            score = float(raw_scores[i])
            if score >= SSD_CONF:
                box = raw_boxes[i]
                ymin, xmin, ymax, xmax = box[0], box[1], box[2], box[3]
                x1, y1, x2, y2 = float(xmin), float(ymin), float(xmax), float(ymax)

                x1, y1, x2, y2 = max(0, x1), max(0, y1), max(0, x2), max(0, y2)
                x1, y1, x2, y2 = min(1, x1), min(1, y1), min(1, x2), min(1, y2)
                
                if (x2 - x1) > 0.01 and (y2 - y1) > 0.01:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(score)
                    labels.append(int(raw_classes[i]))

        return boxes, scores, labels

# ==========================================
# CLASS: LINE COUNTER
# ==========================================

class LineCounter:
    def __init__(self):
        self.lines = {}
        self.counted_ids = set()

    def add_line(self, p1, p2, name):
        self.lines[name] = {'p1': p1, 'p2': p2, 'color': (0, 255, 255)}

    def check(self, tid, prev_pt, curr_pt):
        if tid in self.counted_ids: return False
        
        for name, ln in self.lines.items():
            if intersect(prev_pt, curr_pt, ln['p1'], ln['p2']):
                prev_side = get_line_side(prev_pt, ln['p1'], ln['p2'])
                curr_side = get_line_side(curr_pt, ln['p1'], ln['p2'])
                
                if prev_side > 0 and curr_side <= 0: 
                    self.counted_ids.add(tid)
                    ln['color'] = (0, 0, 255)
                    return True
        return False

    def draw(self, frame):
        for name, ln in self.lines.items():
            cv2.line(frame, ln['p1'], ln['p2'], ln['color'], 3)
            mid_x = int((ln['p1'][0] + ln['p2'][0]) / 2)
            mid_y = int((ln['p1'][1] + ln['p2'][1]) / 2)
            cv2.putText(frame, name, (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        return frame


# ==========================================
# MAIN CLASS: VEHICLE DETECTOR
# ==========================================
class VehicleDetector:
    def __init__(self, lines_config=None, yolo_path='WeightModel/WeightBaru/best.onnx', ssd_path='WeightModel/WeightBaru/model.onnx'):
        
        print("⏳ Loading YOLO...")
        self.yolo_path = yolo_path
        if not os.path.exists(yolo_path):
             print(f"⚠️ System will attempt to download yolov8n.pt")
        
        try:
            self.yolo = YOLO(yolo_path, task='detect')
            print(f"✅ YOLO Loaded: {yolo_path}")
        except Exception as e:
            print(f"⚠️ Failed load custom YOLO: {e}")
            self.yolo = YOLO('yolov8n.pt', task='detect')

        print("⏳ Loading SSD...")
        self.ssd = SSDDetector(ssd_path)

        self.tracker = SimpleTracker(max_lost=15, iou_threshold=0.3)
        self.counter = LineCounter()
        
        if lines_config:
            for line_name, coords in lines_config.items():
                self.counter.add_line(coords[0], coords[1], line_name)
        
        self.prev_pos = {}
        self.counts = { "Golongan II": 0, "Golongan IVA": 0, "Golongan IVB": 0, "Golongan VB": 0 }
        self.frame_id = 0
        self._cached_ssd_preds = []
        self._ssd_frame_counter = 0
        self.clahe_mode = "auto"
        init_db()
    
    def reset_tracker(self):
        print("🔄 MEMORY WIPE: Resetting Ensemble Tracker State...")
        self.prev_pos = {} 
        self.counts = { "Golongan II": 0, "Golongan IVA": 0, "Golongan IVB": 0, "Golongan VB": 0 }
        self.frame_id = 0
        self._cached_ssd_preds = []
        
        if hasattr(self, 'tracker'):
            self.tracker.tracks = {}
            self.tracker.next_id = 1

    def clamp_box(self, box):
        return [max(0.0, min(1.0, x)) for x in box]

    def detect_objects(self, frame, allowed_classes=None):
        self.frame_id += 1
        
        raw_detections = self.predict_raw(frame, model_type='ensemble') 
        tracked_objects = self.tracker.update(raw_detections)

        for obj in tracked_objects:
            x1, y1, x2, y2, tid, cid = obj
            tid = int(tid)
            cid_int = int(cid)
            
            vtype = 'unknown'
            if cid_int == 0: vtype = 'Golongan II'
            elif cid_int == 1: vtype = 'Golongan IVA'
            elif cid_int == 2: vtype = 'Golongan IVB'
            elif cid_int == 3: vtype = 'Golongan VB'
            
            if allowed_classes and vtype not in allowed_classes: continue 
            if vtype == 'unknown': continue

            curr_pt = (int((x1 + x2) / 2), int(y2))

            if tid in self.prev_pos:
                if self.counter.check(tid, self.prev_pos[tid], curr_pt):
                    if vtype in self.counts:
                        self.counts[vtype] += 1
                        save_to_db(vtype, tid, source="Ensemble") 
                        cv2.circle(frame, curr_pt, 15, (0, 0, 255), -1)

            self.prev_pos[tid] = curr_pt

            color = (0, 255, 0)
            if vtype == 'Golongan II':    color = (255, 100, 0)
            elif vtype == 'Golongan IVA': color = (0, 255, 0)
            elif vtype == 'Golongan IVB': color = (0, 255, 255)
            elif vtype == 'Golongan VB':  color = (0, 0, 255)
            
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"ID:{tid} {vtype}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        frame = self.counter.draw(frame)
        return frame, self.counts, 0

    def predict_raw(self, frame, model_type='ensemble'):
        self._ssd_frame_counter += 1
        processed_frame = enhance_night_glare_clahe(frame, mode=getattr(self, 'clahe_mode', 'auto'))
        h, w = frame.shape[:2]
        
        yolo_preds = []
        ssd_preds = []

        if model_type in ('yolov8', 'ensemble'):
            y_res = self.yolo.predict(processed_frame, conf=YOLO_CONF, verbose=False)[0]
            if len(y_res.boxes) > 0:
                # FIX: Ambil dari tensor agar dijamin iterasi berjalan sebagai list
                for b in y_res.boxes:
                    box_norm = self.clamp_box(b.xyxyn.cpu().numpy()[0].tolist())
                    yolo_preds.append({
                        'box': box_norm,
                        'score': float(b.conf),
                        'class_id': int(b.cls)
                    })

        if model_type in ('ssd', 'ensemble'):
            run_ssd_now = (model_type == 'ssd') or (self._ssd_frame_counter % SSD_SKIP_INTERVAL == 0)
            if run_ssd_now:
                s_boxes, s_scores, s_labels_raw = self.ssd.detect(frame)
                s_labels = [label - 1 for label in s_labels_raw] 
                for i in range(len(s_scores)):
                    ssd_preds.append({
                        'box': s_boxes[i],
                        'score': s_scores[i],
                        'class_id': s_labels[i]
                    })
                if model_type == 'ensemble':
                    self._cached_ssd_preds = ssd_preds
            else:
                ssd_preds = getattr(self, '_cached_ssd_preds', [])

        if model_type == 'ensemble':
            final_preds_norm = confidence_aware_fusion(yolo_preds, ssd_preds, iou_thresh=ENSEMBLE_IOU_THRESH)
        elif model_type == 'ssd':
            final_preds_norm = ssd_preds
        else:
            final_preds_norm = yolo_preds

        boxes_nms = []
        scores_nms = []
        class_ids_nms = []

        for p in final_preds_norm:
            x1 = int(p['box'][0] * w)
            y1 = int(p['box'][1] * h)
            x2 = int(p['box'][2] * w)
            y2 = int(p['box'][3] * h)
            
            boxes_nms.append([x1, y1, x2 - x1, y2 - y1])
            scores_nms.append(float(p['score']))
            class_ids_nms.append(p['class_id'])

        # FIX: Penanganan aman NMSBoxes (Cross-version kompatibel)
        if len(boxes_nms) > 0:
            indices = cv2.dnn.NMSBoxes(boxes_nms, scores_nms, 0.25, 0.4)
            final_results_pixel = []
            
            if indices is not None and len(indices) > 0:
                # Aman untuk opencv yang return tuple maupun numpy array
                flat_indices = indices.flatten() if hasattr(indices, 'flatten') else indices
                for i in flat_indices:
                    idx = int(i[0] if isinstance(i, (list, np.ndarray)) else i)
                    box = boxes_nms[idx]
                    final_results_pixel.append({
                        'box': [box[0], box[1], box[0]+box[2], box[1]+box[3]],
                        'score': scores_nms[idx],
                        'class_id': class_ids_nms[idx]
                    })
            return final_results_pixel
        else:
            return []