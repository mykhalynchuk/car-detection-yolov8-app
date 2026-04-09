import sys
import cv2
import os

from ultralytics import YOLO
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog, QApplication, QHBoxLayout


class AnalyzeThread(QThread):
    # Signal to return processed image to the main GUI thread
    resultSignal = pyqtSignal(object)

    # Signal to send detected objects info as text to GUI
    resultTextSignal = pyqtSignal(str)

    def __init__(self, imagePath, model):
        super().__init__()
        self.imagePath = imagePath
        self.model = model

        # Color mapping for different detected classes
        self.COLORS =  {
            "car" : (0, 255, 0),
            "truck" : (255, 0, 0),
            "bus" : (0, 0, 255)
        }

    def run(self):
        #Load image from file
        img = cv2.imread(self.imagePath)

        # Check if image was loaded successfully
        if img is None:
            print("Image not loaded")
            return

        # Run YOLO model inference on the image
        results = self.model(img, imgsz=640)


        # If no objects detected, return original image
        if results[0].boxes is None:
            self.resultSignal.emit(img)
            self.resultTextSignal.emit("No objects detected")
            return

        count = 0
        lines = []

        # Process all detected bounding boxes
        for box in results[0].boxes:
            classId = int(box.cls[0])
            className = self.model.names[classId]
            confidence = float(box.conf[0])

            # Filter only relevant classes
            if className in ["car", "truck", "bus"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Select color based on object class
                color = self.COLORS.get(className, (0, 255, 0))

                # Draw bounding box around detected object
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                # Draw label with class name and confidence score
                cv2.putText(img, f"{className} {confidence:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)

                count += 1
                lines.append(f"{className} ({confidence:.2f})")

            # Prepare detection summary text for UI
            infoText = f"Detected objects: {count}\n\n" + "\n".join(lines)

        # Send processed image back to GUI
        self.resultSignal.emit(img)


        # Send detection info text back to GUI
        self.resultTextSignal.emit(infoText)


class App(QWidget):
    def __init__(self):
        super().__init__()

        # Load pretrained YOLO model
        self.model = YOLO("yolov8n.pt")

        self.thread = None
        self.imagePath = None

        # Main horizontal layout that splits UI into image area and control panel
        self.mainLayout = QHBoxLayout()

        # QLabel used as the main image display area
        self.imageLabel = QLabel("Image")
        self.imageLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageLabel.setMinimumSize(600, 400)

        # QLabel used for displaying detection info
        self.infoLabel = QLabel("Info")
        self.infoLabel.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.infoLabel.setWordWrap(True)

        # Right-side vertical layout for control buttons
        self.rightLayout = QVBoxLayout()

        # Button to load image from filesystem
        self.btnLoadImage = QPushButton("Load Image")
        self.btnLoadImage.clicked.connect(self.loadImage)

        # Button to start analysis
        self.btnAnalyze = QPushButton("Analyze")
        self.btnAnalyze.clicked.connect(self.analyzeImg)

        # Button to clear current image
        self.btnClear = QPushButton("Clear")
        self.btnClear.clicked.connect(self.clearImg)

        # Add flexible spacing so buttons are centered vertically
        self.rightLayout.addStretch()

        # Add control buttons to the right panel
        self.rightLayout.addWidget(self.infoLabel)
        self.rightLayout.addWidget(self.btnLoadImage)
        self.rightLayout.addWidget(self.btnAnalyze)
        self.rightLayout.addWidget(self.btnClear)

        # Add bottom spacing for better visual balance
        self.rightLayout.addStretch()

        # Add widgets to the main layout with proportional space distribution
        self.mainLayout.addWidget(self.imageLabel, stretch=4)
        self.mainLayout.addLayout(self.rightLayout, stretch=1)

        # Set main layout for the widget
        self.setLayout(self.mainLayout)

    def loadImage(self):
        # Open file dialog and get image path
        imagePath, _ = QFileDialog.getOpenFileName()

        if imagePath:
            self.imagePath = imagePath
            img = cv2.imread(imagePath)
            self.showImage(img)


    def analyzeImg(self):
        # Validate that image is selected
        if not self.imagePath:
            self.imageLabel.setText("Upload a photo")
            return

        # Check if file still exists
        if not os.path.exists(self.imagePath):
            self.imageLabel.setText("File does not exist")
            return

        # Stop previous thread if it's still running
        if self.thread and self.thread.isRunning():
            self.thread.wait()

        # Start new background analysis thread
        self.thread = AnalyzeThread(self.imagePath, self.model)

        # Connect signals from thread to UI handlers
        self.thread.resultSignal.connect(self.showImage)
        self.thread.resultTextSignal.connect(self.showText)

        self.thread.start()


    def showImage(self, img):
        # Convert OpenCV BGR image to RGB format for Qt
        rgbImage = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w, ch = rgbImage.shape
        bytesPerLine = ch * w

        # Convert numpy image to QImage
        qtImage = QImage(
            rgbImage.data,
            w, h,
            bytesPerLine,
            QImage.Format.Format_RGB888
        )

        # Display image in QLabel with proper scaling
        self.imageLabel.setPixmap(QPixmap.fromImage(qtImage).scaled(
            self.imageLabel.width(),
            self.imageLabel.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

    def showText(self, text):
        # Update UI with detection results text
        self.infoLabel.setText(text)


    def clearImg(self):
        # Stop running thread if needed
        if self.thread and self.thread.isRunning():
            self.thread.wait()


        # Reset UI state
        self.imageLabel.clear()
        self.infoLabel.clear()
        self.imagePath = None

app = QApplication(sys.argv)

window = App()
window.show()

app.exec()