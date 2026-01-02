# Face Emotion Detector 😊😢😮😠😐

A real-time facial emotion detection application built **entirely using Digital Image Processing techniques** — no machine learning or deep learning models required.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Overview

This project demonstrates that effective emotion detection can be achieved through classical computer vision and image processing techniques. The application analyzes facial features in real-time using geometric and texture-based analysis to classify emotions into five categories:

- **Happy** 😊
- **Sad** 😢
- **Surprised** 😮
- **Angry** 😠
- **Neutral** 😐

## 🔬 Technical Approach

### Pure Digital Image Processing

Unlike modern approaches that rely on Convolutional Neural Networks (CNNs) or pre-trained deep learning models, this project uses **only classical image processing techniques**:

| Technique | Purpose |
|-----------|---------|
| **Color Space Conversion** | YCrCb color space for skin detection |
| **Morphological Operations** | Noise removal and region refinement |
| **Edge Detection** | Canny edge detection for feature extraction |
| **Histogram Equalization** | CLAHE for contrast enhancement |
| **Contour Analysis** | Face and mouth region detection |
| **Sobel Operators** | Gradient analysis for eyebrow detection |
| **Thresholding** | Binary segmentation for feature isolation |

### Processing Pipeline

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Capture   │ -> │  Face       │ -> │  Feature    │ -> │  Emotion    │
│   Frame     │    │  Detection  │    │  Extraction │    │  Classification
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                         │                   │                   │
                         v                   v                   v
                   Skin Color          Analyze:            Rule-Based
                   Segmentation        - Eyes              Scoring
                   + Haar Cascade      - Eyebrows          System
                                       - Mouth
```

## 🧠 How It Works

### 1. Face Detection
- **Primary Method**: Skin color segmentation using YCrCb color space
- **Fallback Method**: Haar Cascade classifier
- **Smoothing**: Temporal smoothing to reduce detection jitter

### 2. Face Preprocessing
```python
# Convert to grayscale
gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
# Resize to standard dimensions
gray = cv2.resize(gray, (200, 200))
# Apply CLAHE for contrast enhancement
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray = clahe.apply(gray)
# Gaussian blur for noise reduction
gray = cv2.GaussianBlur(gray, (3, 3), 0)
```

### 3. Facial Region Segmentation
The face is divided into three key regions based on facial proportions:
- **Eyebrow Region**: Top 25% of face
- **Eye Region**: 25-50% of face height
- **Mouth Region**: 65-90% of face height

### 4. Feature Extraction

#### Eye Analysis
- Edge detection to measure eye openness
- White pixel ratio for wide-eye detection
- Variance analysis for expression intensity

#### Eyebrow Analysis
- Sobel operators for vertical/horizontal gradients
- Texture analysis using Laplacian variance
- Center region intensity for furrowing detection

#### Mouth Analysis
- Dark pixel ratio (open mouth detection)
- Aspect ratio (width vs height)
- Contour analysis for smile detection
- Horizontal line detection for lip position

### 5. Emotion Classification
A **rule-based scoring system** analyzes extracted features:

```
Example: Happy Detection
├── Wide mouth (aspect ratio > 2.5) → +4 points
├── Mouth width > 45% of face → +4 points
├── Visible teeth (dark ratio with wide aspect) → +3 points
├── Horizontal mouth lines → +2 points
└── Relaxed eyebrows → +1 point
```

### 6. Temporal Smoothing
Emotions are smoothed over 8 frames using majority voting to reduce flickering.

## 📁 Project Structure

```
FaceEmotionDetector/
├── emotion_detector_gui.py    # Main application file
├── README.md                  # Documentation
└── requirements.txt           # Python dependencies
```

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- Webcam

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/FaceEmotionDetector.git
   cd FaceEmotionDetector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python emotion_detector_gui.py
   ```

## 📦 Dependencies

```
opencv-python>=4.5.0
numpy>=1.19.0
Pillow>=8.0.0
```

## 🖥️ GUI Features

- **Real-time webcam feed** with face detection overlay
- **Live emotion display** with corresponding emoji
- **Score visualization** for all emotion categories
- **Start/Stop controls** for camera management
- **Dark theme** interface for comfortable viewing

## 🎨 Emotion Color Coding

| Emotion | Color | Emoji |
|---------|-------|-------|
| Happy | 🟢 Green | 😊 |
| Sad | 🔵 Blue | 😢 |
| Surprised | 🟡 Yellow | 😮 |
| Angry | 🔴 Red | 😠 |
| Neutral | ⚪ Gray | 😐 |

## 🔧 Customization

### Adjusting Sensitivity
You can modify the scoring thresholds in the `classify_emotion()` function to tune detection sensitivity for your use case.

### Adding New Emotions
1. Add color mapping in `EMOTION_COLORS` and `EMOTION_COLORS_RGB`
2. Add emoji in `EMOTION_EMOJIS`
3. Add scoring rules in `classify_emotion()`

## 📊 Limitations

- **Lighting Sensitivity**: Works best in well-lit environments
- **Frontal Faces**: Optimized for front-facing camera angles
- **Single Face**: Processes one face at a time
- **Skin Tone**: Skin color detection may need adjustment for different skin tones

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- OpenCV library for image processing functions
- Haar Cascade classifiers for fallback face detection

---

<p align="center">
  <b>Built with ❤️ using pure Digital Image Processing</b>
</p>
