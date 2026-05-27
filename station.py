#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════╗
║        BIONIC BIRD - GROUND STATION v1.0                ║
║        Advanced Vision & Detection System               ║
╚══════════════════════════════════════════════════════════╝
Author: Bionic Bird Project
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import os
import csv
import json
import urllib.request
from datetime import datetime
from PIL import Image, ImageTk
import sys

# ─────────────────────────────────────────────
#  YOLO LOADER
# ─────────────────────────────────────────────
YOLO_CFG   = "yolov3.cfg"
YOLO_WEIGHTS = "yolov3.weights"
COCO_NAMES = "coco.names"

COCO_CLASSES = [
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "sofa","pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush","tree",
    "flower","grass","building","sky","water","road","sidewalk","fence","wall"
]

COLORS = np.random.uniform(0, 255, size=(len(COCO_CLASSES), 3))

def load_yolo():
    """Load YOLO model if weights exist, else use HOG fallback."""
    if os.path.exists(YOLO_WEIGHTS) and os.path.exists(YOLO_CFG):
        try:
            net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CFG)
            layer_names = net.getLayerNames()
            out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
            print("[YOLO] Loaded YOLOv3 successfully.")
            return net, out_layers, True
        except Exception as e:
            print(f"[YOLO] Load failed: {e}")
    print("[YOLO] Weights not found. Using HOG pedestrian detector as fallback.")
    return None, None, False

# ─────────────────────────────────────────────
#  HOG FALLBACK DETECTOR
# ─────────────────────────────────────────────
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

def hog_detect(frame):
    """Fallback: detect humans using HOG."""
    small = cv2.resize(frame, (640, 480))
    rects, _ = hog.detectMultiScale(small, winStride=(8,8), padding=(4,4), scale=1.05)
    detections = []
    sx = frame.shape[1] / 640
    sy = frame.shape[0] / 480
    for (x, y, w, h) in rects:
        detections.append({
            "label": "person",
            "confidence": 0.75,
            "box": (int(x*sx), int(y*sy), int(w*sx), int(h*sy))
        })
    return detections

def yolo_detect(net, out_layers, frame, conf_thresh=0.5, nms_thresh=0.4):
    """Run YOLO detection on frame."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416,416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(out_layers)

    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > conf_thresh:
                cx, cy, bw, bh = (detection[:4] * np.array([w, h, w, h])).astype(int)
                x, y = cx - bw//2, cy - bh//2
                boxes.append([x, y, bw, bh])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)
    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            label = COCO_CLASSES[class_ids[i]] if class_ids[i] < len(COCO_CLASSES) else f"class_{class_ids[i]}"
            detections.append({
                "label": label,
                "confidence": confidences[i],
                "box": (x, y, bw, bh)
            })
    return detections

# ─────────────────────────────────────────────
#  VISION FILTERS
# ─────────────────────────────────────────────
def apply_filter(frame, mode):
    if mode == "Normal":
        return frame
    elif mode == "Night Vision":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)
        green = np.zeros_like(frame)
        green[:,:,1] = eq
        return cv2.addWeighted(frame, 0.1, green, 0.9, 0)
    elif mode == "Thermal":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        return thermal
    elif mode == "Edge":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elif mode == "B&W":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif mode == "Infrared":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ir = cv2.applyColorMap(gray, cv2.COLORMAP_HOT)
        return ir
    elif mode == "Negative":
        return cv2.bitwise_not(frame)
    elif mode == "Cartoon":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(frame, 9, 300, 300)
        return cv2.bitwise_and(color, color, mask=edges)
    elif mode == "Sepia":
        kernel = np.array([[0.272,0.534,0.131],[0.349,0.686,0.168],[0.393,0.769,0.189]])
        sepia = cv2.transform(frame.astype(np.float32), kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)
    return frame

# ─────────────────────────────────────────────
#  DRAW DETECTIONS ON FRAME
# ─────────────────────────────────────────────
def draw_detections(frame, detections, show_labels=True):
    for det in detections:
        label = det["label"]
        conf  = det["confidence"]
        x, y, w, h = det["box"]
        idx = COCO_CLASSES.index(label) if label in COCO_CLASSES else 0
        color = tuple(map(int, COLORS[idx % len(COLORS)]))
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        if show_labels:
            txt = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x, y-th-8), (x+tw+4, y), color, -1)
            cv2.putText(frame, txt, (x+2, y-4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    return frame

# ─────────────────────────────────────────────
#  HUD OVERLAY
# ─────────────────────────────────────────────
def draw_hud(frame, fps, mode, det_count, recording, mission_time):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Corner brackets
    bracket_color = (0, 255, 80)
    bl = 30
    for (cx, cy) in [(20,20),(w-20,20),(20,h-20),(w-20,h-20)]:
        dx = 1 if cx < w//2 else -1
        dy = 1 if cy < h//2 else -1
        cv2.line(overlay,(cx,cy),(cx+dx*bl,cy),bracket_color,2)
        cv2.line(overlay,(cx,cy),(cx,cy+dy*bl),bracket_color,2)

    # Crosshair
    cx, cy = w//2, h//2
    cv2.line(overlay,(cx-20,cy),(cx-5,cy),(0,255,80),1)
    cv2.line(overlay,(cx+5,cy),(cx+20,cy),(0,255,80),1)
    cv2.line(overlay,(cx,cy-20),(cx,cy-5),(0,255,80),1)
    cv2.line(overlay,(cx,cy+5),(cx,cy+20),(0,255,80),1)
    cv2.circle(overlay,(cx,cy),3,(0,255,80),1)

    # Top-left info
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(overlay, f"BIONIC BIRD GS", (10,18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,80), 1)
    cv2.putText(overlay, ts, (10,34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,255,180), 1)
    cv2.putText(overlay, f"MODE: {mode}", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,255), 1)
    cv2.putText(overlay, f"FPS: {fps:.1f}", (10,66), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,255), 1)

    # Top-right
    cv2.putText(overlay, f"DETECTIONS: {det_count}", (w-160,18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,200,0), 1)
    cv2.putText(overlay, f"T+ {mission_time}", (w-130,34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,200,0), 1)
    if recording:
        cv2.circle(overlay,(w-20,20),7,(0,0,255),-1)
        cv2.putText(overlay,"REC",(w-55,24),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,255),1)

    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    return frame

# ─────────────────────────────────────────────
#  MAIN APPLICATION CLASS
# ─────────────────────────────────────────────
class BionicBirdGroundStation:
    def __init__(self, root):
        self.root = root
        self.root.title("BIONIC BIRD — GROUND STATION v1.0")
        self.root.configure(bg="#050d15")
        self.root.geometry("1400x860")
        self.root.minsize(1100, 700)

        # State
        self.cap = None
        self.running = False
        self.recording = False
        self.video_writer = None
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()
        self.start_time = time.time()
        self.current_frame = None
        self.detections = []
        self.detection_log = []
        self.esp_url = tk.StringVar(value="http://192.168.0.112")
        self.vision_mode = tk.StringVar(value="Normal")
        self.detect_enabled = tk.BooleanVar(value=True)
        self.show_hud = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.conf_thresh = tk.DoubleVar(value=0.5)
        self.source_var = tk.StringVar(value="Auto")
        self.status_var = tk.StringVar(value="● INITIALIZING...")
        self.cam_source = None  # "esp" or "webcam"

        # Load YOLO
        self.yolo_net, self.yolo_layers, self.yolo_ok = load_yolo()

        self._build_ui()
        self._connect_camera()

    # ──────────────────────────────────────────
    #  UI BUILD
    # ──────────────────────────────────────────
    def _build_ui(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        self._build_left_panel()
        self._build_center()
        self._build_right_panel()
        self._build_statusbar()

    def _build_left_panel(self):
        lf = tk.Frame(self.root, bg="#060e18", width=240)
        lf.grid(row=0, column=0, sticky="ns", padx=(6,0), pady=6)
        lf.grid_propagate(False)

        # Logo
        logo = tk.Label(lf, text="🦅 S.U.D.H.A", font=("Courier New", 14, "bold"),
                        fg="#00ff50", bg="#060e18")
        logo.pack(pady=(14,2))
        tk.Label(lf, text="GROUND STATION v1.0", font=("Courier New", 7),
                 fg="#2a6a3a", bg="#060e18").pack()

        self._sep(lf)

        # Camera source
        self._section(lf, "📡 CAMERA SOURCE")
        for txt, val in [("Auto (ESP→Webcam)","Auto"),("ESP32-CAM","ESP"),("Webcam","Webcam")]:
            tk.Radiobutton(lf, text=txt, variable=self.source_var, value=val,
                           bg="#060e18", fg="#aaddaa", selectcolor="#0a1f10",
                           activebackground="#060e18", font=("Courier New",8),
                           command=self._connect_camera).pack(anchor="w", padx=12)

        tk.Label(lf, text="ESP URL:", bg="#060e18", fg="#556655", font=("Courier New",7)).pack(anchor="w",padx=12,pady=(6,0))
        tk.Entry(lf, textvariable=self.esp_url, bg="#0a1a0a", fg="#00cc44",
                 insertbackground="#00ff50", font=("Courier New",7), relief="flat",
                 bd=1, highlightbackground="#1a3a1a", highlightthickness=1).pack(fill="x",padx=12,pady=(0,4))

        self._btn(lf, "⟳  RECONNECT", self._connect_camera, "#00aa33")
        self._sep(lf)

        # Vision modes
        self._section(lf, "👁  VISION MODE")
        modes = ["Normal","Night Vision","Thermal","Infrared","Edge","B&W","Negative","Cartoon","Sepia"]
        for m in modes:
            tk.Radiobutton(lf, text=m, variable=self.vision_mode, value=m,
                           bg="#060e18", fg="#aaddaa", selectcolor="#0a1f10",
                           activebackground="#060e18", font=("Courier New",8)).pack(anchor="w",padx=12)

        self._sep(lf)

        # Detection
        self._section(lf, "🔍 DETECTION")
        tk.Checkbutton(lf, text="Enable Detection", variable=self.detect_enabled,
                       bg="#060e18", fg="#aaddaa", selectcolor="#0a1f10",
                       activebackground="#060e18", font=("Courier New",8)).pack(anchor="w",padx=12)
        tk.Checkbutton(lf, text="Show HUD", variable=self.show_hud,
                       bg="#060e18", fg="#aaddaa", selectcolor="#0a1f10",
                       activebackground="#060e18", font=("Courier New",8)).pack(anchor="w",padx=12)
        tk.Checkbutton(lf, text="Show Labels", variable=self.show_labels,
                       bg="#060e18", fg="#aaddaa", selectcolor="#0a1f10",
                       activebackground="#060e18", font=("Courier New",8)).pack(anchor="w",padx=12)

        tk.Label(lf, text="Confidence:", bg="#060e18", fg="#556655", font=("Courier New",7)).pack(anchor="w",padx=12,pady=(8,0))
        self.conf_label = tk.Label(lf, text="50%", bg="#060e18", fg="#00ff50", font=("Courier New",8))
        self.conf_label.pack(anchor="e",padx=14)
        conf_slider = tk.Scale(lf, from_=0.1, to=1.0, resolution=0.05,
                               variable=self.conf_thresh, orient="horizontal",
                               bg="#060e18", fg="#aaddaa", troughcolor="#0a1a0a",
                               highlightthickness=0, showvalue=False,
                               command=lambda v: self.conf_label.config(text=f"{float(v):.0%}"))
        conf_slider.pack(fill="x", padx=12)

        self._sep(lf)
        self._btn(lf, "📸  CAPTURE FRAME", self._capture, "#006699")
        self._btn(lf, "⏺  START RECORDING", self._toggle_record, "#990033")
        self._sep(lf)
        self._btn(lf, "💾  EXPORT LOG CSV", self._export_log, "#555500")
        self._btn(lf, "📁  OPEN OUTPUT DIR", self._open_output, "#224422")

        lf.pack_propagate(False)

    def _build_center(self):
        cf = tk.Frame(self.root, bg="#050d15")
        cf.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        cf.grid_rowconfigure(0, weight=1)
        cf.grid_columnconfigure(0, weight=1)

        # Camera canvas
        cam_frame = tk.Frame(cf, bg="#0a1520", bd=0,
                             highlightbackground="#00ff50", highlightthickness=1)
        cam_frame.grid(row=0, column=0, sticky="nsew")
        cam_frame.grid_rowconfigure(0, weight=1)
        cam_frame.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(cam_frame, bg="#000000", cursor="crosshair",
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._canvas_w = 860
        self._canvas_h = 540

        # Bottom metrics bar
        mb = tk.Frame(cf, bg="#060e18", height=52)
        mb.grid(row=1, column=0, sticky="ew", pady=(4,0))
        mb.grid_propagate(False)

        metrics = [
            ("FPS", "fps_val", "0.0"),
            ("DETECTIONS", "det_val", "0"),
            ("SOURCE", "src_val", "—"),
            ("MODE", "mode_val", "NORMAL"),
            ("MISSION TIME", "time_val", "00:00:00"),
            ("FRAMES", "frame_val", "0"),
        ]
        for i, (lbl, attr, init) in enumerate(metrics):
            f = tk.Frame(mb, bg="#060e18")
            f.pack(side="left", expand=True, fill="both", padx=1)
            tk.Label(f, text=lbl, bg="#060e18", fg="#334433",
                     font=("Courier New",6)).pack(pady=(6,0))
            v = tk.Label(f, text=init, bg="#060e18", fg="#00ff50",
                         font=("Courier New",11,"bold"))
            v.pack()
            setattr(self, attr, v)

    def _build_right_panel(self):
        rf = tk.Frame(self.root, bg="#060e18", width=260)
        rf.grid(row=0, column=2, sticky="ns", padx=(0,6), pady=6)
        rf.grid_propagate(False)

        self._section(rf, "📋 DETECTION LOG")

        # Log listbox with scrollbar
        lb_frame = tk.Frame(rf, bg="#060e18")
        lb_frame.pack(fill="both", expand=True, padx=6, pady=4)
        scrollbar = tk.Scrollbar(lb_frame)
        scrollbar.pack(side="right", fill="y")
        self.log_box = tk.Listbox(lb_frame, yscrollcommand=scrollbar.set,
                                  bg="#030a05", fg="#88cc88", font=("Courier New",7),
                                  selectbackground="#0a2a0a", bd=0,
                                  highlightthickness=0, activestyle="none")
        self.log_box.pack(fill="both", expand=True)
        scrollbar.config(command=self.log_box.yview)

        self._sep(rf)
        self._section(rf, "📊 OBJECT COUNTS")

        self.count_frame = tk.Frame(rf, bg="#060e18")
        self.count_frame.pack(fill="x", padx=6)
        self.count_labels = {}

        self._sep(rf)
        self._section(rf, "⚙️  QUICK CONTROLS")

        quick = [
            ("NIGHT VISION", lambda: self.vision_mode.set("Night Vision")),
            ("THERMAL",      lambda: self.vision_mode.set("Thermal")),
            ("EDGE DETECT",  lambda: self.vision_mode.set("Edge")),
            ("NORMAL",       lambda: self.vision_mode.set("Normal")),
        ]
        for txt, cmd in quick:
            self._btn(rf, txt, cmd, "#1a3a2a")

        self._sep(rf)

        # Yolo info
        yolo_color = "#00ff50" if self.yolo_ok else "#ff5500"
        yolo_txt = "YOLOv3 ✓ LOADED" if self.yolo_ok else "HOG FALLBACK ACTIVE"
        tk.Label(rf, text=yolo_txt, bg="#060e18", fg=yolo_color,
                 font=("Courier New",7,"bold")).pack(pady=(4,0))
        if not self.yolo_ok:
            tk.Label(rf, text="Place yolov3.weights/.cfg\n+ coco.names for full YOLO",
                     bg="#060e18", fg="#553300", font=("Courier New",6),
                     justify="center").pack()

    def _build_statusbar(self):
        sb = tk.Frame(self.root, bg="#020809", height=22)
        sb.grid(row=1, column=0, columnspan=3, sticky="ew")
        tk.Label(sb, textvariable=self.status_var, bg="#020809", fg="#00aa33",
                 font=("Courier New",8), anchor="w").pack(side="left",padx=10)
        tk.Label(sb, text="BIONIC BIRD PROJECT  |  GROUND STATION  |  VISION & DETECTION SYSTEM",
                 bg="#020809", fg="#1a3a1a", font=("Courier New",7)).pack(side="right",padx=10)

    # ──────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────
    def _sep(self, parent):
        tk.Frame(parent, bg="#0d2010", height=1).pack(fill="x", padx=8, pady=6)

    def _section(self, parent, text):
        tk.Label(parent, text=text, bg="#060e18", fg="#007722",
                 font=("Courier New",8,"bold"), anchor="w").pack(fill="x",padx=10,pady=(4,2))

    def _btn(self, parent, text, cmd, color="#1a3a1a"):
        btn = tk.Button(parent, text=text, command=cmd, bg=color, fg="#ccffcc",
                        font=("Courier New",8,"bold"), relief="flat", bd=0,
                        activebackground="#2a5a2a", activeforeground="#ffffff",
                        cursor="hand2", pady=4)
        btn.pack(fill="x", padx=10, pady=2)
        return btn

    def _on_canvas_resize(self, event):
        self._canvas_w = event.width
        self._canvas_h = event.height

    # ──────────────────────────────────────────
    #  CAMERA CONNECTION
    # ──────────────────────────────────────────
    def _connect_camera(self):
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
            self.cap = None

        src = self.source_var.get()
        connected = False

        if src in ("Auto","ESP"):
            # Try ESP cam MJPEG stream
            url = self.esp_url.get()
            try:
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        self.cap = cap
                        self.cam_source = "ESP32-CAM"
                        connected = True
                        self.status_var.set(f"● CONNECTED → ESP32-CAM  [{url}]")
                        self.src_val.config(text="ESP-CAM")
                else:
                    cap.release()
            except:
                pass

        if not connected and src in ("Auto","Webcam"):
            for idx in range(4):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        self.cap = cap
                        self.cam_source = f"Webcam [{idx}]"
                        connected = True
                        self.status_var.set(f"● CONNECTED → Webcam (index {idx})")
                        self.src_val.config(text=f"CAM-{idx}")
                        break
                    cap.release()

        if not connected:
            self.status_var.set("✗ NO CAMERA FOUND — Check connections")
            self.src_val.config(text="NONE")
            self._show_no_cam()
            return

        self.start_time = time.time()
        self.running = True
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()

    def _show_no_cam(self):
        h, w = 480, 640
        img = np.zeros((h,w,3), np.uint8)
        cv2.putText(img, "NO CAMERA SIGNAL", (w//2-150,h//2-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,80,0), 2)
        cv2.putText(img, "Check ESP URL or webcam connection", (w//2-190,h//2+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,60,0), 1)
        self._display_frame(img)

    # ──────────────────────────────────────────
    #  CAPTURE LOOP
    # ──────────────────────────────────────────
    def _capture_loop(self):
        detect_every = 6  # run detection every N frames for perf
        frame_n = 0
        last_detections = []

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # ESP can drop frames
                time.sleep(0.05)
                continue

            self.frame_count += 1
            frame_n += 1

            # FPS calc
            now = time.time()
            elapsed = now - self.last_fps_time
            if elapsed >= 0.5:
                self.fps = self.frame_count / (now - self.start_time)
                self.last_fps_time = now

            # Vision filter
            mode = self.vision_mode.get()
            filtered = apply_filter(frame.copy(), mode)

            # Detection
            if self.detect_enabled.get() and frame_n % detect_every == 0:
                small = cv2.resize(filtered, (0,0), fx=0.5, fy=0.5)
                if self.yolo_ok:
                    last_detections = yolo_detect(self.yolo_net, self.yolo_layers,
                                                  small, self.conf_thresh.get())
                    # Scale boxes back
                    for d in last_detections:
                        x,y,w,h = d["box"]
                        d["box"] = (x*2,y*2,w*2,h*2)
                else:
                    last_detections = hog_detect(frame)

                self.detections = last_detections
                self._update_log(last_detections)

            # Draw detections
            if self.detect_enabled.get() and last_detections:
                draw_detections(filtered, last_detections, self.show_labels.get())

            # HUD
            mission_t = str(time.strftime('%H:%M:%S', time.gmtime(now - self.start_time)))
            if self.show_hud.get():
                filtered = draw_hud(filtered, self.fps, mode,
                                    len(last_detections), self.recording, mission_t)

            self.current_frame = filtered.copy()

            # Recording
            if self.recording and self.video_writer:
                self.video_writer.write(filtered)

            # Display
            self._display_frame(filtered)

            # Update metrics labels (thread-safe via after)
            self.root.after(0, self._update_metrics, mission_t, len(last_detections), mode)

    def _update_metrics(self, mission_t, det_count, mode):
        self.fps_val.config(text=f"{self.fps:.1f}")
        self.det_val.config(text=str(det_count))
        self.time_val.config(text=mission_t)
        self.frame_val.config(text=str(self.frame_count))
        self.mode_val.config(text=mode[:8].upper())

    # ──────────────────────────────────────────
    #  DISPLAY
    # ──────────────────────────────────────────
    def _display_frame(self, frame):
        try:
            cw, ch = self._canvas_w, self._canvas_h
            fh, fw = frame.shape[:2]
            scale = min(cw/fw, ch/fh)
            nw, nh = int(fw*scale), int(fh*scale)
            resized = cv2.resize(frame, (nw, nh))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            ox, oy = (cw-nw)//2, (ch-nh)//2
            self.canvas.create_image(ox, oy, anchor="nw", image=photo)
            self.canvas._photo = photo  # prevent GC
        except:
            pass

    # ──────────────────────────────────────────
    #  DETECTION LOG
    # ──────────────────────────────────────────
    def _update_log(self, detections):
        if not detections:
            return
        ts = datetime.now().strftime("%H:%M:%S")
        counts = {}
        for d in detections:
            lbl = d["label"]
            counts[lbl] = counts.get(lbl,0) + 1
            entry = f"[{ts}] {lbl} {d['confidence']:.0%}"
            self.detection_log.append({
                "time": ts, "label": lbl,
                "confidence": f"{d['confidence']:.2f}",
                "mode": self.vision_mode.get(),
                "source": self.cam_source
            })

        self.root.after(0, self._update_log_ui, ts, counts)

    def _update_log_ui(self, ts, counts):
        for lbl, cnt in counts.items():
            entry = f"[{ts}] {lbl} ×{cnt}"
            self.log_box.insert(0, entry)
            if self.log_box.size() > 200:
                self.log_box.delete(200)

        # Update count summary
        for w in self.count_frame.winfo_children():
            w.destroy()
        all_counts = {}
        for row in self.detection_log[-200:]:
            all_counts[row["label"]] = all_counts.get(row["label"],0)+1
        for lbl, cnt in sorted(all_counts.items(), key=lambda x:-x[1])[:10]:
            f = tk.Frame(self.count_frame, bg="#060e18")
            f.pack(fill="x")
            tk.Label(f, text=lbl, bg="#060e18", fg="#88bb88",
                     font=("Courier New",7), width=14, anchor="w").pack(side="left")
            tk.Label(f, text=str(cnt), bg="#060e18", fg="#00ff50",
                     font=("Courier New",7,"bold")).pack(side="right")

    # ──────────────────────────────────────────
    #  CAPTURE / RECORD
    # ──────────────────────────────────────────
    def _capture(self):
        if self.current_frame is None:
            messagebox.showwarning("No Frame","No camera frame available.")
            return
        os.makedirs("captures",exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"captures/bionic_{ts}.jpg"
        cv2.imwrite(path, self.current_frame)
        self.status_var.set(f"📸 Captured → {path}")

    def _toggle_record(self):
        if not self.recording:
            if self.current_frame is None:
                messagebox.showwarning("No Frame","No camera frame available.")
                return
            os.makedirs("recordings",exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"recordings/bionic_{ts}.avi"
            h, w = self.current_frame.shape[:2]
            self.video_writer = cv2.VideoWriter(path,
                cv2.VideoWriter_fourcc(*'XVID'), 20, (w,h))
            self.recording = True
            self.status_var.set(f"⏺ RECORDING → {path}")
        else:
            self.recording = False
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            self.status_var.set("⏹ Recording stopped.")

    def _export_log(self):
        if not self.detection_log:
            messagebox.showinfo("Log","No detections logged yet.")
            return
        os.makedirs("logs",exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"logs/detections_{ts}.csv"
        with open(path,"w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["time","label","confidence","mode","source"])
            writer.writeheader()
            writer.writerows(self.detection_log)
        self.status_var.set(f"💾 Log exported → {path}")

    def _open_output(self):
        for folder in ["captures","recordings","logs"]:
            os.makedirs(folder, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(".")
        elif sys.platform == "darwin":
            os.system("open .")
        else:
            os.system("xdg-open .")

    # ──────────────────────────────────────────
    #  CLEANUP
    # ──────────────────────────────────────────
    def on_close(self):
        self.running = False
        time.sleep(0.2)
        if self.recording and self.video_writer:
            self.video_writer.release()
        if self.cap:
            self.cap.release()
        self.root.destroy()


# ─────────────────────────────────────────────
#  SPLASH SCREEN
# ─────────────────────────────────────────────
def show_splash(root):
    splash = tk.Toplevel(root)
    splash.overrideredirect(True)
    splash.configure(bg="#020b08")
    w, h = 500, 300
    sw = splash.winfo_screenwidth()
    sh = splash.winfo_screenheight()
    splash.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    tk.Label(splash, text="🦅", font=("",64), bg="#020b08").pack(pady=(30,0))
    tk.Label(splash, text="BIONIC BIRD", font=("Courier New",22,"bold"),
             fg="#00ff50", bg="#020b08").pack()
    tk.Label(splash, text="GROUND STATION v1.0", font=("Courier New",10),
             fg="#006622", bg="#020b08").pack()
    tk.Label(splash, text="Vision · Detection · Command · Control",
             font=("Courier New",8), fg="#003311", bg="#020b08").pack(pady=(4,0))

    prog_var = tk.DoubleVar()
    style = ttk.Style()
    style.theme_use("default")
    style.configure("green.Horizontal.TProgressbar",
                    background="#00ff50", troughcolor="#020b08",
                    bordercolor="#020b08", lightcolor="#00ff50", darkcolor="#00aa33")
    pb = ttk.Progressbar(splash, variable=prog_var, maximum=100,
                          length=300, style="green.Horizontal.TProgressbar")
    pb.pack(pady=20)
    status = tk.Label(splash, text="Loading...", font=("Courier New",8),
                      fg="#004422", bg="#020b08")
    status.pack()

    msgs = ["Initializing systems...","Loading YOLO models...","Starting vision engine...",
            "Connecting sensors...","Ready for takeoff!"]
    def animate(i=0):
        if i < 100:
            prog_var.set(i)
            status.config(text=msgs[min(i//20, len(msgs)-1)])
            splash.after(18, animate, i+1)
        else:
            splash.destroy()

    animate()
    splash.grab_set()
    root.wait_window(splash)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    show_splash(root)
    root.deiconify()
    app = BionicBirdGroundStation(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
