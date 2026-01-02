# -*- coding: utf-8 -*-
import cv2
import numpy as np
from collections import Counter
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import threading

# =========================================================
# GLOBAL VARIABLES FOR SMOOTHING
# =========================================================
last_face = None
frames_without_face = 0
emotion_history = []

# =========================================================
# EMOTION COLORS (BGR FORMAT for OpenCV)
# =========================================================
EMOTION_COLORS = {
    'Happy': (0, 255, 0),        # Green
    'Sad': (255, 0, 0),          # Blue
    'Surprised': (0, 255, 255),  # Yellow
    'Angry': (0, 0, 255),        # Red
    'Neutral': (200, 200, 200)   # Gray
}

# RGB format for tkinter
EMOTION_COLORS_RGB = {
    'Happy': '#00ff00',
    'Sad': '#0000ff',
    'Surprised': '#ffff00',
    'Angry': '#ff0000',
    'Neutral': '#c8c8c8'
}

EMOTION_EMOJIS = {
    'Happy': '😊',
    'Sad': '😢',
    'Surprised': '😮',
    'Angry': '😠',
    'Neutral': '😐'
}

# =========================================================
# FACE PREPROCESSING
# =========================================================
def preprocess_face(face_bgr):
    """Convert face to grayscale and enhance for feature extraction."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (200, 200))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray

# =========================================================
# SPLIT FACE INTO REGIONS
# =========================================================
def split_face(face_gray):
    """Split face into eyebrow, eye, and mouth regions based on facial proportions."""
    h, w = face_gray.shape
    eyebrow_region = face_gray[0:int(0.25*h), :]
    eye_region = face_gray[int(0.25*h):int(0.50*h), :]
    mouth_region = face_gray[int(0.65*h):int(0.90*h), :]
    return eyebrow_region, eye_region, mouth_region

# =========================================================
# ANALYZE EYES
# =========================================================
def analyze_eyes(eye_region):
    """Analyze eyes for openness and expression."""
    h, w = eye_region.shape
    left_eye = eye_region[:, :w//2]
    right_eye = eye_region[:, w//2:]
    edges_left = cv2.Canny(left_eye, 30, 100)
    edges_right = cv2.Canny(right_eye, 30, 100)
    total_edges = np.sum(edges_left > 0) + np.sum(edges_right > 0)
    _, white_mask = cv2.threshold(eye_region, 200, 255, cv2.THRESH_BINARY)
    white_ratio = np.sum(white_mask > 0) / white_mask.size
    eye_variance = np.var(eye_region)
    return {
        'edges': total_edges,
        'white_ratio': white_ratio,
        'variance': eye_variance
    }

# =========================================================
# ANALYZE EYEBROWS
# =========================================================
def analyze_eyebrows(eyebrow_region):
    """Analyze eyebrows for furrowing and raising."""
    h, w = eyebrow_region.shape
    brow_area = eyebrow_region[int(0.4*h):, :]
    edges = cv2.Canny(brow_area, 40, 120)
    brow_edges = np.sum(edges > 0)
    sobel_v = cv2.Sobel(brow_area, cv2.CV_64F, 1, 0, ksize=3)
    vertical_intensity = np.sum(np.abs(sobel_v))
    sobel_h = cv2.Sobel(brow_area, cv2.CV_64F, 0, 1, ksize=3)
    horizontal_intensity = np.sum(np.abs(sobel_h))
    laplacian = cv2.Laplacian(brow_area, cv2.CV_64F)
    texture = np.var(laplacian)
    center = brow_area[:, w//3:2*w//3]
    center_edges = cv2.Canny(center, 30, 100)
    center_intensity = np.sum(center_edges > 0)
    return {
        'edges': brow_edges,
        'vertical': vertical_intensity,
        'horizontal': horizontal_intensity,
        'texture': texture,
        'center': center_intensity
    }

# =========================================================
# ANALYZE MOUTH
# =========================================================
def analyze_mouth(mouth_region):
    """Analyze mouth for smile, openness, and shape."""
    h, w = mouth_region.shape
    center = mouth_region[int(0.2*h):int(0.8*h), int(0.15*w):int(0.85*w)]
    edges = cv2.Canny(center, 30, 100)
    mouth_edges = np.sum(edges > 0)
    _, dark_mask = cv2.threshold(center, 70, 255, cv2.THRESH_BINARY_INV)
    dark_ratio = np.sum(dark_mask > 0) / dark_mask.size
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mouth_width = 0
    mouth_height = 0
    mouth_aspect = 1.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 30:
            x, y, mw, mh = cv2.boundingRect(largest)
            mouth_width = mw / w
            mouth_height = mh / h
            mouth_aspect = mw / max(mh, 1)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, h_kernel)
    horizontal_score = np.sum(h_lines > 0)
    return {
        'edges': mouth_edges,
        'dark_ratio': dark_ratio,
        'width': mouth_width,
        'height': mouth_height,
        'aspect': mouth_aspect,
        'horizontal': horizontal_score
    }

# =========================================================
# CLASSIFY EMOTION
# =========================================================
def classify_emotion(eye_features, brow_features, mouth_features):
    """Classify emotion based on extracted features using rule-based scoring."""
    scores = {
        'Happy': 0,
        'Sad': 0,
        'Surprised': 0,
        'Angry': 0,
        'Neutral': 0
    }
    
    eye_edges = eye_features['edges']
    eye_white = eye_features['white_ratio']
    brow_vertical = brow_features['vertical']
    brow_horizontal = brow_features['horizontal']
    brow_texture = brow_features['texture']
    brow_center = brow_features['center']
    mouth_dark = mouth_features['dark_ratio']
    mouth_width = mouth_features['width']
    mouth_height = mouth_features['height']
    mouth_aspect = mouth_features['aspect']
    mouth_horizontal = mouth_features['horizontal']
    mouth_edges = mouth_features['edges']
    
    # HAPPY
    if mouth_aspect > 3.0:
        scores['Happy'] += 6
    elif mouth_aspect > 2.5:
        scores['Happy'] += 4
    elif mouth_aspect > 2.0:
        scores['Happy'] += 2
    if mouth_width > 0.45:
        scores['Happy'] += 4
    elif mouth_width > 0.35:
        scores['Happy'] += 2
    elif mouth_width > 0.28:
        scores['Happy'] += 1
    if mouth_dark > 0.05 and mouth_aspect > 2.0:
        scores['Happy'] += 3
    if mouth_horizontal > 30:
        scores['Happy'] += 2
    if brow_texture < 50000:
        scores['Happy'] += 1
    
    # SAD
    if mouth_dark < 0.05:
        scores['Sad'] += 4
    elif mouth_dark < 0.07:
        scores['Sad'] += 2
    if mouth_width < 0.28:
        scores['Sad'] += 3
    elif mouth_width < 0.35:
        scores['Sad'] += 2
    if mouth_aspect < 1.8:
        scores['Sad'] += 3
    elif mouth_aspect < 2.2:
        scores['Sad'] += 1
    if eye_white < 0.015:
        scores['Sad'] += 2
    if eye_edges < 350:
        scores['Sad'] += 4
    elif eye_edges < 450:
        scores['Sad'] += 2
    if brow_texture < 38000:
        scores['Sad'] += 2
    if mouth_edges < 140:
        scores['Sad'] += 3
    elif mouth_edges < 180:
        scores['Sad'] += 1
    if mouth_dark < 0.05 and eye_edges < 400 and mouth_width < 0.32:
        scores['Sad'] += 4
    
    # SURPRISED (stricter thresholds to reduce false positives)
    if mouth_dark > 0.15 and mouth_aspect < 2.0:
        scores['Surprised'] += 3
    elif mouth_dark > 0.12 and mouth_aspect < 1.8:
        scores['Surprised'] += 2
    if mouth_aspect < 1.6 and mouth_dark > 0.12:
        scores['Surprised'] += 3
    elif mouth_aspect < 1.8 and mouth_dark > 0.14:
        scores['Surprised'] += 2
    if mouth_height > 0.30 and mouth_aspect < 2.0:
        scores['Surprised'] += 2
    elif mouth_height > 0.25 and mouth_aspect < 1.8:
        scores['Surprised'] += 1
    if eye_white > 0.03:
        scores['Surprised'] += 2
    if eye_edges > 650:
        scores['Surprised'] += 1
    if brow_horizontal > 120000:
        scores['Surprised'] += 1
    
    # ANGRY
    if brow_vertical > 70000:
        scores['Angry'] += 3
    if brow_center > 80:
        scores['Angry'] += 3
    if brow_texture > 55000:
        scores['Angry'] += 2
    if mouth_dark < 0.06 and mouth_edges > 150:
        scores['Angry'] += 2
    if eye_edges > 500:
        scores['Angry'] += 1
    if mouth_aspect < 2.3 and mouth_dark < 0.07:
        scores['Angry'] += 2
    
    # NEUTRAL
    if 0.02 < mouth_dark < 0.07:
        scores['Neutral'] += 2
    if 1.5 < mouth_aspect < 2.3:
        scores['Neutral'] += 2
    if 400 < eye_edges < 550:
        scores['Neutral'] += 2
    if 35000 < brow_texture < 50000:
        scores['Neutral'] += 2
    if 0.25 < mouth_width < 0.38:
        scores['Neutral'] += 1
    
    # CONFLICT RESOLUTION
    if mouth_aspect > 2.5:
        scores['Surprised'] = max(0, scores['Surprised'] - 6)
        scores['Sad'] = max(0, scores['Sad'] - 4)
    if mouth_aspect > 2.0 and mouth_width > 0.3:
        scores['Surprised'] = max(0, scores['Surprised'] - 4)
    if mouth_aspect > 2.8 and mouth_width > 0.35:
        scores['Sad'] = max(0, scores['Sad'] - 5)
        scores['Angry'] = max(0, scores['Angry'] - 3)
    if mouth_dark > 0.12 and mouth_aspect < 2.3:
        scores['Sad'] = max(0, scores['Sad'] - 4)
        scores['Neutral'] = max(0, scores['Neutral'] - 4)
    if brow_vertical > 80000 and brow_center > 100:
        scores['Happy'] = max(0, scores['Happy'] - 3)
    if mouth_dark < 0.03 and mouth_width < 0.25:
        scores['Happy'] = max(0, scores['Happy'] - 3)
        scores['Surprised'] = max(0, scores['Surprised'] - 4)
    
    # Additional Surprised conflict resolution
    if mouth_dark < 0.10:
        scores['Surprised'] = max(0, scores['Surprised'] - 3)
    if mouth_aspect > 2.0:
        scores['Surprised'] = max(0, scores['Surprised'] - 4)
    if eye_white < 0.025:
        scores['Surprised'] = max(0, scores['Surprised'] - 2)
    if mouth_height < 0.20:
        scores['Surprised'] = max(0, scores['Surprised'] - 3)
    
    max_score = max(scores.values())
    if max_score < 4:
        return 'Neutral', scores
    emotion = max(scores, key=scores.get)
    return emotion, scores

# =========================================================
# SMOOTH EMOTION (REDUCE FLICKERING)
# =========================================================
def smooth_emotion(emotion):
    """Smooth emotion over multiple frames to reduce flickering."""
    global emotion_history
    emotion_history.append(emotion)
    if len(emotion_history) > 8:
        emotion_history.pop(0)
    return Counter(emotion_history).most_common(1)[0][0]

# =========================================================
# DETECT FACE USING SKIN COLOR
# =========================================================
def detect_face(frame):
    """Detect face using skin color segmentation."""
    global last_face, frames_without_face
    h, w = frame.shape[:2]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Try skin-color based detection first
    if not contours:
        best_face = None
    else:
        best_face = None
        best_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 5000:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect = cw / max(ch, 1)
            if 0.5 < aspect < 1.5 and area > best_area:
                best_area = area
                best_face = (x, y, cw, ch)
    
    if best_face is None:
        # Fallback: Haar cascade frontal face detector for static images
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Improve contrast slightly for photos
        gray = cv2.equalizeHist(gray)
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            face_cascade = cv2.CascadeClassifier(cascade_path)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        except Exception:
            faces = ()

        if len(faces) > 0:
            # Pick largest detected face
            largest = max(faces, key=lambda r: r[2] * r[3])
            x, y, cw, ch = largest
            best_face = (x, y, cw, ch)
        else:
            frames_without_face += 1
            if frames_without_face < 15 and last_face is not None:
                return last_face
            return None
    
    frames_without_face = 0
    last_face = best_face
    return best_face

# =========================================================
# DRAW CORNER BRACKETS
# =========================================================
def draw_corner_brackets(frame, x, y, w, h, color, thickness=3):
    """Draw stylish corner brackets around face."""
    corner_len = min(w, h) // 4
    cv2.line(frame, (x, y), (x + corner_len, y), color, thickness)
    cv2.line(frame, (x, y), (x, y + corner_len), color, thickness)
    cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, thickness)
    cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, thickness)
    cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, thickness)
    cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)

# =========================================================
# PROCESS FRAME
# =========================================================
def process_frame(frame):
    """Process a single frame and detect emotion."""
    fh, fw = frame.shape[:2]
    face_box = detect_face(frame)
    
    if face_box is None:
        return frame, None, None
    
    x, y, w, h = face_box
    x = max(0, x)
    y = max(0, y)
    w = min(w, fw - x)
    h = min(h, fh - y)
    
    if w < 30 or h < 30:
        return frame, None, None
    
    face = frame[y:y+h, x:x+w]
    if face.size == 0:
        return frame, None, None
    
    face_gray = preprocess_face(face)
    eyebrow_region, eye_region, mouth_region = split_face(face_gray)
    eye_features = analyze_eyes(eye_region)
    brow_features = analyze_eyebrows(eyebrow_region)
    mouth_features = analyze_mouth(mouth_region)
    raw_emotion, scores = classify_emotion(eye_features, brow_features, mouth_features)
    emotion = smooth_emotion(raw_emotion)
    color = EMOTION_COLORS.get(emotion, (200, 200, 200))
    
    draw_corner_brackets(frame, x, y, w, h, color, thickness=3)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = emotion
    label_size, _ = cv2.getTextSize(label, font, 1.0, 2)
    label_y = y - 15 if y > 50 else y + h + 35
    cv2.rectangle(frame, (x, label_y - label_size[1] - 10),
                  (x + label_size[0] + 20, label_y + 5), color, -1)
    cv2.putText(frame, label, (x + 10, label_y - 3), font, 1.0, (0, 0, 0), 2)
    
    return frame, emotion, scores

# =========================================================
# GUI APPLICATION
# =========================================================
class EmotionDetectorGUI:
    def __init__(self, window):
        self.window = window
        self.window.title("Emotion Detector - AI Face Recognition")
        self.window.geometry("1200x750")
        self.window.configure(bg='#1a1a2e')
        self.window.resizable(False, False)
        
        self.cap = None
        self.is_running = False
        self.current_emotion = "Neutral"
        self.current_scores = {}
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title frame
        title_frame = tk.Frame(self.window, bg='#16213e', height=70)
        title_frame.pack(fill=tk.X, pady=0)
        
        title_label = tk.Label(title_frame, text="🎭 EMOTION DETECTOR", 
                               font=('Arial', 28, 'bold'), 
                               bg='#16213e', fg='#00d4ff')
        title_label.pack(pady=15)
        
        # Main content frame
        content_frame = tk.Frame(self.window, bg='#1a1a2e')
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left panel - Video feed
        left_panel = tk.Frame(content_frame, bg='#16213e', relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        video_label = tk.Label(left_panel, text="Video Feed", 
                              font=('Arial', 12, 'bold'), 
                              bg='#16213e', fg='#ffffff')
        video_label.pack(pady=10)
        
        self.video_frame = tk.Label(left_panel, bg='#000000', relief=tk.SUNKEN, bd=3)
        self.video_frame.pack(padx=15, pady=(0, 15), fill=tk.BOTH, expand=True)
        
        # Right panel - Controls and info
        right_panel = tk.Frame(content_frame, bg='#16213e', width=320, relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)
        
        # Emotion display
        emotion_display_frame = tk.Frame(right_panel, bg='#0f3460', relief=tk.RAISED, bd=2)
        emotion_display_frame.pack(fill=tk.X, padx=15, pady=15)
        
        emotion_title = tk.Label(emotion_display_frame, text="Current Emotion", 
                                font=('Arial', 14, 'bold'), 
                                bg='#0f3460', fg='#00d4ff')
        emotion_title.pack(pady=(10, 5))
        
        self.emotion_emoji_label = tk.Label(emotion_display_frame, text="😐", 
                                           font=('Arial', 60), 
                                           bg='#0f3460')
        self.emotion_emoji_label.pack(pady=5)
        
        self.emotion_text_label = tk.Label(emotion_display_frame, text="Neutral", 
                                          font=('Arial', 20, 'bold'), 
                                          bg='#0f3460', fg='#ffffff')
        self.emotion_text_label.pack(pady=(0, 10))
        
        # Scores display
        scores_frame = tk.Frame(right_panel, bg='#0f3460', relief=tk.RAISED, bd=2)
        scores_frame.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        scores_title = tk.Label(scores_frame, text="Emotion Scores", 
                               font=('Arial', 12, 'bold'), 
                               bg='#0f3460', fg='#00d4ff')
        scores_title.pack(pady=10)
        
        self.score_labels = {}
        for emotion in ['Happy', 'Sad', 'Surprised', 'Angry', 'Neutral']:
            frame = tk.Frame(scores_frame, bg='#0f3460')
            frame.pack(fill=tk.X, padx=15, pady=3)
            
            emoji = tk.Label(frame, text=EMOTION_EMOJIS[emotion], 
                           font=('Arial', 14), bg='#0f3460')
            emoji.pack(side=tk.LEFT)
            
            name = tk.Label(frame, text=emotion, 
                          font=('Arial', 11), bg='#0f3460', fg='#ffffff', width=10, anchor='w')
            name.pack(side=tk.LEFT, padx=5)
            
            score_label = tk.Label(frame, text="0", 
                                  font=('Arial', 11, 'bold'), 
                                  bg='#0f3460', fg=EMOTION_COLORS_RGB[emotion])
            score_label.pack(side=tk.RIGHT)
            
            self.score_labels[emotion] = score_label
        
        tk.Label(scores_frame, text="", bg='#0f3460').pack(pady=5)
        
        # Control buttons
        btn_frame = tk.Frame(right_panel, bg='#16213e')
        btn_frame.pack(fill=tk.X, padx=15, pady=15)
        
        self.start_btn = tk.Button(btn_frame, text="▶ Start Camera", 
                                   command=self.start_camera,
                                   font=('Arial', 12, 'bold'),
                                   bg='#00d4ff', fg='#000000',
                                   activebackground='#00a8cc',
                                   relief=tk.RAISED, bd=3,
                                   cursor='hand2')
        self.start_btn.pack(fill=tk.X, pady=5)
        
        self.stop_btn = tk.Button(btn_frame, text="⏹ Stop Camera", 
                                  command=self.stop_camera,
                                  font=('Arial', 12, 'bold'),
                                  bg='#e94560', fg='#ffffff',
                                  activebackground='#c23250',
                                  relief=tk.RAISED, bd=3,
                                  cursor='hand2',
                                  state=tk.DISABLED)
        self.stop_btn.pack(fill=tk.X, pady=5)
        
        self.load_btn = tk.Button(btn_frame, text="📁 Load Image", 
                                  command=self.load_image,
                                  font=('Arial', 12, 'bold'),
                                  bg='#f39c12', fg='#000000',
                                  activebackground='#e67e22',
                                  relief=tk.RAISED, bd=3,
                                  cursor='hand2')
        self.load_btn.pack(fill=tk.X, pady=5)

        # Status message
        self.status_label = tk.Label(right_panel, text="Ready", 
                         font=('Arial', 10),
                         bg='#16213e', fg='#a0a0a0')
        self.status_label.pack(fill=tk.X, padx=15, pady=(0, 10))
        
        # Info section
        info_frame = tk.Frame(right_panel, bg='#0f3460', relief=tk.RAISED, bd=2)
        info_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))
        
        info_title = tk.Label(info_frame, text="ℹ️ Information", 
                             font=('Arial', 11, 'bold'), 
                             bg='#0f3460', fg='#00d4ff')
        info_title.pack(pady=10)
        
        info_text = """
Detected Emotions:
        
😊 Happy - Smiling
😢 Sad - Droopy face
😮 Surprised - Wide eyes
😠 Angry - Furrowed brows
😐 Neutral - Relaxed
        
Position your face clearly
in front of the camera for
best results.
        """
        
        info_label = tk.Label(info_frame, text=info_text, 
                            font=('Arial', 9), 
                            bg='#0f3460', fg='#ffffff',
                            justify=tk.LEFT)
        info_label.pack(padx=15, pady=(0, 10))
        
    def start_camera(self):
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.is_running = True
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            self.load_btn.config(state=tk.DISABLED)
            self.set_status("Camera started", '#00d4ff')
            self.update_frame()
    
    def stop_camera(self):
        if self.is_running:
            self.is_running = False
            if self.cap:
                self.cap.release()
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.load_btn.config(state=tk.NORMAL)
            # Clear video frame
            self.video_frame.config(image='', bg='#000000')
            self.set_status("Camera stopped", '#a0a0a0')
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if file_path:
            image = cv2.imread(file_path)
            if image is not None:
                self.set_status("Analyzing image...", '#00d4ff')
                # Process the image
                processed_frame, emotion, scores = process_frame(image)
                
                # Update display
                if emotion:
                    self.update_emotion_display(emotion, scores)
                    self.set_status(f"Detected: {emotion}", EMOTION_COLORS_RGB.get(emotion, '#00d4ff'))
                else:
                    self.set_status("No face detected in image", '#e94560')
                
                # Display the processed image
                self.display_image(processed_frame)
    
    def display_image(self, frame):
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit display
        display_height = 600
        display_width = 750
        h, w = frame_rgb.shape[:2]
        aspect = w / h
        
        if aspect > display_width / display_height:
            new_w = display_width
            new_h = int(new_w / aspect)
        else:
            new_h = display_height
            new_w = int(new_h * aspect)
        
        frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
        
        # Convert to PhotoImage
        img = Image.fromarray(frame_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_frame.imgtk = imgtk
        self.video_frame.config(image=imgtk)
    
    def update_frame(self):
        if self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Process frame
                processed_frame, emotion, scores = process_frame(frame)
                
                # Update emotion display
                if emotion:
                    self.update_emotion_display(emotion, scores)
                
                # Display the frame
                self.display_image(processed_frame)
            
            # Schedule next update
            self.window.after(10, self.update_frame)
    
    def update_emotion_display(self, emotion, scores):
        if emotion != self.current_emotion:
            self.current_emotion = emotion
            self.emotion_emoji_label.config(text=EMOTION_EMOJIS.get(emotion, '😐'))
            self.emotion_text_label.config(text=emotion, fg=EMOTION_COLORS_RGB.get(emotion, '#ffffff'))
        
        if scores:
            self.current_scores = scores
            for emo, score in scores.items():
                if emo in self.score_labels:
                    self.score_labels[emo].config(text=str(score))
    
    def on_closing(self):
        self.stop_camera()
        self.window.destroy()

    def set_status(self, message, color='#a0a0a0'):
        self.status_label.config(text=message, fg=color)

# =========================================================
# MAIN
# =========================================================
def main():
    root = tk.Tk()
    app = EmotionDetectorGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
