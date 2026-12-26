# Installation Guide (Windows)

## Prerequisites

- **Python**: 3.10 – 3.13 (64-bit)
- **pip**: Included with Python
- **Optional GPU**: NVIDIA CUDA-compatible GPU with appropriate PyTorch CUDA build (CPU works out of the box)
- **Optional Webcam**: Standard USB/integrated camera (Demo Mode requires no camera)

## Step-by-Step Setup

1. Open PowerShell or Command Prompt inside the project folder:

   ```powershell
   cd Smart-Traffic-Control-System
   ```

2. Create a virtual environment:

   ```powershell
   python -m venv venv
   ```

3. Activate the virtual environment on Windows:

   ```powershell
   venv\Scripts\activate
   ```

   *(On PowerShell, if execution policy blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

4. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. *(Optional)* Create a `.env` file from the template to customize secrets, port, or thresholds:

   ```powershell
   copy .env.example .env
   ```

6. Run the application:

   ```powershell
   python run.py
   ```

7. Open the dashboard in your browser:

   ```text
   http://127.0.0.1:5000
   ```

## YOLOv8 Model Weights

- Default weights (`yolov8n.pt`) are stored in `models/yolov8n.pt`.
- When you upload a video, image, or start webcam mode, the application automatically downloads `yolov8n.pt` into `models/` if missing (requires internet on first download).
- You can also place `yolov8n.pt` manually inside `models/` for offline usage.

## Running Automated Tests

```powershell
pytest -v
```

## Troubleshooting

- **Webcam fails to open**: Verify camera permissions in Windows Privacy Settings, close apps using the camera (Zoom/Teams), or try camera index `1` on the Live Monitoring page.
- **Slow video inference on CPU**: Lower the upload resolution or increase the confidence threshold slightly in **Settings**.
- **Model download fails offline**: Use **Demo Mode** to explore the full simulation, density, fairness, signal, and analytics workflow, or manually place `yolov8n.pt` in `models/`.
