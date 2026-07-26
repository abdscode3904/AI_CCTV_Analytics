\# 📷 AI CCTV Analytics



A professional Computer Vision project built using \*\*Python\*\*, \*\*OpenCV\*\*, and \*\*YOLOv8\*\* for real-time people detection from images, videos, and live webcam streams.



This project demonstrates practical AI surveillance features including live detection, automatic snapshot capture, processed video generation, and CSV event logging.



\---



\## 🚀 Features



\- ✅ Image Detection

\- ✅ Video Detection

\- ✅ Live Webcam Detection

\- ✅ YOLOv8 Person Detection

\- ✅ Confidence Score Display

\- ✅ FPS Counter

\- ✅ People Counter

\- ✅ Automatic Snapshot Capture

\- ✅ CSV Detection Logging

\- ✅ Processed Video Saving



\---
## 📂 Project Structure



AI\_CCTV\_Analytics/



├── models/

│ └── yolov8n.pt

│

├── uploads/

│ ├── sample.jpg

│ └── sample.mp4

│

├── outputs/

│ ├── detected\_image.jpg

│ ├── processed\_video.mp4

│ └── detection\_\*.jpg

│

├── logs/

│ └── detections.csv

│

├── image.py

├── video.py

├── webcam.py

├── requirements.txt

└── README.md



\---
## 🛠 Requirements



\- Python 3.11

\- OpenCV

\- Ultralytics YOLOv8

\- NumPy

\- Pandas



\---
## ⚙ Installation



Clone the repository:



```bash

git clone https://github.com/yourusername/AI\_CCTV\_Analytics.git

```



Go to the project folder:



```bash

cd AI\_CCTV\_Analytics

```



Create a virtual environment:



```bash

python -m venv venv

```



Activate the virtual environment:



\### Windows



```bash

venv\\Scripts\\activate

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\---
## ▶ Usage



\### Image Detection



Place an image inside the \*\*uploads\*\* folder and rename it:



```

sample.jpg

```



Run:



```bash

python image.py

```



The detected image will be saved in:



```

outputs/detected\_image.jpg

```



\---



\### Video Detection



Place a video inside the \*\*uploads\*\* folder and rename it:



```

sample.mp4

```



Run:



```bash

python video.py

```



The processed video will be saved in:



```

outputs/processed\_video.mp4

```



\---



\### Webcam Detection



Run:



```bash

python webcam.py

```



Press \*\*Q\*\* to exit the application.



\---
## 📊 Output



The application generates:



\- Processed images

\- Processed videos

\- Snapshot images

\- Detection logs (CSV)



Output files are automatically saved in:



```

outputs/

```



Detection logs are stored in:



```

logs/detections.csv

```



\---
## 🚀 Future Improvements



\- RTSP/IP Camera Support

\- Mobile Camera Streaming

\- Multi-Class Detection

\- Face Detection

\- Vehicle Detection

\- Intrusion Detection

\- Line Crossing Detection

\- Email Alerts

\- Telegram Notifications

\- Database Integration

\- Multi-Camera Support

\- Desktop GUI

\- Web Dashboard



\---
## 👨‍💻 Author



\*\*Abdul Bari\*\*



Robotics \& AI Engineering Student



Computer Vision • Embedded AI • Robotics



\---
## 📄 License



This project is created for educational, portfolio, and freelance demonstration purposes.



Feel free to use and modify it for learning.



© 2026 Abdul Bari


