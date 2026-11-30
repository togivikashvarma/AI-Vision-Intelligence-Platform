# AI Vision Intelligence Platform

An intelligent computer vision application built using **Python, OpenCV, YOLO, ByteTrack, and Streamlit**. The platform detects and tracks people and vehicles in images and videos, monitors restricted zones, identifies intrusion events, and generates movement heatmaps and analytical reports.

## Project Overview

The AI Vision Intelligence Platform transforms ordinary video footage into useful tracking and security insights.

It combines deep learning-based object detection with object tracking and spatial analytics to support video monitoring and intelligent surveillance applications.

## Key Features

### 1. Image Intelligence
- Upload images in JPG, JPEG, and PNG formats.
- Detect objects using YOLO.
- Display annotated detection results.
- View object detection statistics.

### 2. Video Intelligence
- Upload MP4, AVI, and MOV videos.
- Detect objects using YOLO.
- Track objects using ByteTrack.
- Assign tracking IDs to detected objects.
- Configure detection confidence.
- Configure frame skipping for CPU performance.

### 3. Object Tracking Analytics
- Count unique people.
- Count unique vehicles.
- Track object appearances across video frames.
- Generate tracking records.
- Calculate processing time and processing FPS.

### 4. Entry and Exit Analytics
- Monitor object movement across a virtual line.
- Identify entry events.
- Identify exit events.
- Maintain entry and exit tracking IDs.

### 5. AI Zone Intelligence
- Configure restricted monitoring zones.
- Monitor objects inside configured zones.
- Detect zone entry and exit events.
- Identify potential restricted-area intrusions.
- Maintain zone event history.

### 6. Movement Heatmap Analytics
Generate three movement heatmaps:

- All Objects Heatmap
- Person Movement Heatmap
- Vehicle Movement Heatmap

Visualize detection density and identify frequently occupied areas.

### 7. Reports and Exports
- Export tracking records to CSV.
- Export zone event reports to CSV.
- Download processed tracking videos.
- Download generated heatmap images.
- Explore tracking statistics through Streamlit visualizations.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Interactive dashboard |
| OpenCV | Video and image processing |
| YOLO11 | Object detection |
| ByteTrack | Object tracking |
| Pandas | Data processing and analytics |
| NumPy | Numerical operations |
| Ultralytics | YOLO model integration |

## Project Architecture

```text
AI-Vision-Intelligence/
│
├── app/
│   ├── vision/
│   │   ├── detector.py
│   │   ├── video_processor.py
│   │   ├── zone_detector.py
│   │   ├── intrusion_detector.py
│   │   └── heatmap.py
│   │
│   └── ui/
│       └── streamlit_app.py
│
├── outputs/
│   ├── tracked_videos/
│   ├── tracking_reports/
│   └── heatmaps/
│
├── datasets/
│
├── requirements.txt
│
└── README.md
```

*The structure above is a reference; adjust folder names to match your actual project.*

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Vision-Intelligence.git

cd AI-Vision-Intelligence
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 2: Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

If you do not have a requirements file yet, install the main dependencies:

```powershell
pip install streamlit opencv-python ultralytics pandas numpy
```

### Step 4: Run the Application

```powershell
python -m streamlit run streamlit_app.py
```

If your Streamlit application is inside `app/ui/`, use:

```powershell
python -m streamlit run app/ui/streamlit_app.py
```

Open the local URL displayed in your terminal, normally:

```text
http://localhost:8501
```

## How to Use

1. Launch the Streamlit application.
2. Open the Image Intelligence tab to upload an image.
3. Click Analyze Image to detect objects.
4. Open Video Intelligence to upload a video.
5. Adjust detection confidence and frame interval.
6. Click Start Object Tracking.
7. View tracking performance and unique object statistics.
8. Explore entry/exit and zone intelligence results.
9. Open Tracking Analytics to explore heatmaps and tracking records.
10. Download the generated reports and processed video.

## Important Performance Settings

| Setting | Description |
|---|---|
| Confidence | Controls the minimum detection confidence |
| Frame Skip | Controls how frequently video frames are processed |
| Image Size | Controls YOLO inference image resolution |
| CPU Processing | Suitable for systems without a supported GPU |

For CPU-based systems, start with a frame skip of 3 or 5 and an image size of 416.

## Output Files

The application generates:

- Annotated tracking videos.
- Tracking analytics CSV files.
- Zone event CSV files.
- All-object movement heatmaps.
- Person movement heatmaps.
- Vehicle movement heatmaps.

These files are saved in the configured output directory.

## Current Limitations

- Tracking IDs are not guaranteed to remain consistent after an object is lost and reacquired.
- Entry and exit counts depend on the configured virtual line.
- Detection accuracy depends on video quality, lighting, and model performance.
- Frame skipping reduces processing workload but also reduces the number of observations.
- Heatmaps represent detection density, not exact physical distance or speed.
- The current implementation processes uploaded videos; live webcam intelligence is a planned enhancement.

## Future Enhancements

- Real-time webcam object detection.
- Live YOLO + ByteTrack tracking.
- Real-time intrusion alerts and notifications.
- Configurable restricted-zone polygons.
- Advanced tracking analytics.
- Multi-camera monitoring.
- AI-based anomaly detection.
- Docker containerization.
- Cloud deployment.
- Event history and monitoring dashboard.

## Applications

- Smart surveillance systems.
- Restricted-area monitoring.
- Retail store analytics.
- Traffic monitoring.
- Campus security.
- Industrial safety monitoring.
- People and vehicle movement analysis.

## Learning Outcomes

Through this project, I explored:

- Computer vision and image processing.
- Deep learning-based object detection.
- Multi-object tracking.
- Object ID management.
- Spatial analytics and heatmap generation.
- Real-time data visualization concepts.
- Python application development.
- Building interactive AI dashboards.

## Author

**Vikash Varma**

GitHub: [togivikashvarma](https://github.com/togivikashvarma)

## License

This project is intended for educational, research, and portfolio purposes. Add an appropriate open-source license before distributing it publicly.
