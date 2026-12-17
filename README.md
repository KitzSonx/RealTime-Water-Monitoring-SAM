# 🌊 Real-Time Water Level Monitoring using SAM

**FloodEye** estimates water levels from images captured by an IP camera. It uses the Segment Anything Model (SAM) to segment the target region, converts pixel measurements to water levels using a camera-specific calibration, and sends LINE alerts when the risk category changes.

The monitor reads the gauge from a fixed IP camera, saves snapshots in Google Drive, and sends notifications through LINE.

![Water-level detection result from FloodEye](./media/waterlevel.png)

---

## Usage example

Point an IP camera at the gauge and configure a reference point and calibration for that view. The monitor reads a snapshot, estimates the water level, saves the image, and sends a LINE alert when the risk category changes.

## ⚠️ Credentials

The monitor uses the LINE Messaging API and Google Drive API.

Copy the environment template and provide your own credentials:
1. Create a local `.env` file.
2. Copy the settings from `.env.example`.
3. Fill in your credentials locally.

---

## 🏛️ System flow

The monitor repeats this sequence:

1. **Capture:** Fetch a snapshot from the IP camera URL.
2. **Segment:** Load SAM ViT-B and use `SamPredictor` with `input_point` to create a mask.
3. **Measure:** Calculate the mask height in pixels.
4. **Calibrate:** Convert pixels to meters. The original camera setup used `11 - (height / 35.89)`.
5. **Classify:** Assign the measurement to a risk category (`waterphase`, 1–7).
6. **Log:** Upload the snapshot to Google Drive.
7. **Alert:** If the category changes, send the snapshot, reading, and guidance through LINE.
8. **Repeat:** Wait one minute before capturing the next snapshot.

---

## ✨ Key Features

* **Image segmentation:** Uses SAM to locate the target region in a camera snapshot.
* **Camera-based measurement:** Reads a visible gauge using a fixed IP camera.
* **Pixel-to-meter calibration:** Uses calibration values specific to each camera and mounting position.
* **Image logging:** Archives snapshots in Google Drive.
* **LINE alerts:** Sends an update when the risk category changes.

---

## 🛠️ Technology Stack

* **AI/CV:** PyTorch, Segment Anything Model (SAM), OpenCV, Pillow
* **Backend:** Python
* **APIs:** Google Drive API (via `google-api-python-client`), LINE Messaging API
* **Utilities:** NumPy, Matplotlib, Requests, and PyTz.

---

## ⚙️ Setup & Installation

1.  **Clone Repository:**
    ```bash
    git clone https://github.com/KitzSonx/RealTime-Water-Monitoring-SAM.git
    cd RealTime-Water-Monitoring-SAM
    ```

2.  **Install Segment Anything (SAM):**
    ```bash
    pip install git+https://github.com/facebookresearch/segment-anything.git
    ```

3.  **Install Python Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download SAM Model:**
    The code uses the SAM ViT-B checkpoint.
    ```bash
    mkdir models
    wget -P models https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
    ```
    *Checkpoint files are excluded from version control.*

5.  **Setup Google Drive API:**
    * Create a Google Cloud service account for the Drive integration.
    * Save the service-account credentials locally as `service_account.json`.
    * Use `service_account.json.example` as a structure reference.
    * Keep the real credential file outside version control.

6.  **Configure Environment:**
    * Copy `.env.example` to `.env`.
    * Set `LINE_ACCESS_TOKEN`, `USER_ID`, `PARENT_FOLDER_ID`, and `IP_CAMERA_SNAPSHOT_URL`.

7. **Calibrate the camera:**
    * `INPUT_POINT_X`, `INPUT_POINT_Y`, `CALIBRATION_FACTOR`, and `CALIBRATION_OFFSET` are specific to the original camera setup.
    * Use a snapshot from your installation to select a reference point and fit your own pixel-to-meter conversion.

8.  **Run the Monitor:**
    ```bash
    python src/main.py
    ```

---

## 📄 License

This project is licensed under the MIT License.
