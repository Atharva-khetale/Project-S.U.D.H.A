# 🦋 Project S.U.D.H.A

### *(Sukshma, Udaan, Dharma, Harsh, Avionics)*

A bio-inspired robotic butterfly platform combining **embedded flight control**, **computer vision**, **AI-based detection**, and a custom **ground station system** for real-time monitoring and control.

Project S.U.D.H.A explores lightweight aerial robotics inspired by natural butterfly motion using synchronized servo actuation, sine-wave wing dynamics, RC communication, and intelligent vision processing.

---

# ✨ Core Features

## 🦋 Flight System

* Realistic butterfly-style wing flapping
* Sine-wave servo motion control
* Glide mode
* Perch/resting mode
* RC transmitter control (PPM input)
* Failsafe recovery system

---

## 👁️ Vision & Ground Station System

* Live camera streaming
* ESP32-CAM support
* Webcam fallback mode
* YOLOv3 object detection
* Human detection fallback using HOG detector
* Real-time HUD overlay
* Thermal vision simulation
* Night vision mode
* Infrared visualization
* Edge detection mode
* Cartoon / Sepia filters
* Detection logging system
* Video recording support
* Frame capture support

---

# 🧠 System Architecture

```text id="ttydio"
        RC Controller
              │
              ▼
     Arduino Nano Flight Controller
              │
     ┌────────┴────────┐
     ▼                 ▼
 Wing Servo L     Wing Servo R
              │
              ▼
        Butterfly Motion

──────────────────────────────────

        ESP32-CAM / Webcam
                 │
                 ▼
      Ground Station Software
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
 YOLO Object Detection   Vision Filters
      │                     │
      └──────────┬──────────┘
                 ▼
          Live HUD Display
```

---

# ⚙️ Flight Features

## 🦋 Active Flight Mode

* Dynamic sine-wave wing motion
* Adjustable flap speed via throttle

---

## 🛬 Glide Mode

* Wings stabilize smoothly
* Low-power flight simulation

---

## 🌿 Perch Mode

Activated using:

* CH7 switch
* Low throttle

Behavior:

* Wings move into resting position
* Mimics natural butterfly perching

---

## 🚨 Failsafe Protection

If signal is lost:

* Wings return to center
* LED turns OFF
* System enters standby state

---

# 📡 Ground Station Features

The custom Python-based Ground Station includes:

## 🎯 AI Detection System

* YOLOv3 object detection
* Real-time bounding boxes
* Confidence tracking
* Multi-object classification

Supported detections include:

* Humans
* Vehicles
* Animals
* Environmental objects

Fallback system:

* HOG pedestrian detection if YOLO weights are unavailable

---

## 👁️ Vision Modes

| Mode         | Description                  |
| ------------ | ---------------------------- |
| Normal       | Standard RGB feed            |
| Night Vision | Green enhanced night mode    |
| Thermal      | Heatmap-style thermal effect |
| Infrared     | IR simulation                |
| Edge         | Edge detection               |
| B&W          | Monochrome feed              |
| Negative     | Inverted colors              |
| Cartoon      | Stylized processing          |
| Sepia        | Vintage cinematic filter     |

---

# 🖥️ Ground Station UI Features

* Live HUD overlay
* FPS monitoring
* Detection counter
* Recording indicator
* Mission timer
* Detection logs
* Object statistics
* Quick vision-mode switching
* Capture & recording tools

---

# 🧠 AI & Detection Pipeline

The Ground Station uses:

```text 
OpenCV
YOLOv3
Tkinter GUI
NumPy
PIL
```

Detection Flow:

1. Camera frame acquisition
2. Vision filtering
3. AI object detection
4. Bounding box rendering
5. HUD overlay generation
6. Real-time display

---

# 📌 Hardware Used

| Component       | Quantity |
| --------------- | -------- |
| Arduino Nano    | 1        |
| Servo Motors    | 2        |
| ESP32-CAM       | 1        |
| PPM RC Receiver | 1        |
| LiPo Battery    | 1        |

---

# 📌 Pin Mapping

| Function         | Arduino Nano Pin |
| ---------------- | ---------------- |
| PPM Input        | D2               |
| Left Wing Servo  | D3               |
| Right Wing Servo | D5               |

---

# 🎮 RC Channel Mapping

| Channel | Function              |
| ------- | --------------------- |
| CH1     | Steering              |
| CH2     | Elevator              |
| CH3     | Throttle / Flap Speed |
| CH5     | Steering Trim         |
| CH6     | Pitch Adjustment      |
| CH7     | Perch Mode            |
| CH8     | LED Toggle            |

---

# 📚 Required Libraries

## Arduino

```cpp
Servo.h
PPMReader.h
```

## Python Ground Station

```python
opencv-python
numpy
pillow
tkinter
```

Install Python dependencies:

```bash
pip install opencv-python numpy pillow
```

---

# 🚀 Running the Ground Station

Run:

```bash 
python station.py
```

The software automatically:

* Connects to ESP32-CAM
* Falls back to webcam if unavailable
* Starts AI vision pipeline
* Launches HUD interface

---

# 🧠 Motion Algorithm

Wing motion is generated using sine-wave oscillation:

genui{"math_block_widget_always_prefetch_v2":{"content":"y=\sin(x)"}}

This creates smooth synchronized wing movement for realistic biomimetic flight.

---

# 📂 Project Files

```text 
Nano_BioButtterfly_2servo_sinewave_LED.ino
station.py
```

---

# 🔬 Research Areas Explored

Project S.U.D.H.A combines:

* Biomimetic robotics
* Embedded systems
* AI vision systems
* Lightweight aerial robotics
* Human-machine interaction
* Real-time object detection
* Edge AI systems

---

# 🌍 Potential Applications

* Environmental monitoring
* Pollination robotics
* Wildlife observation
* Swarm robotics research
* Educational robotics
* Lightweight surveillance systems
* Bio-inspired UAV research

---

# 👨‍💻 Developed By

**Atharva Khetale**

Embedded AI • Robotics • Computer Vision • Bio-inspired Systems

---

# 📜 License

Open-source educational and research project.
