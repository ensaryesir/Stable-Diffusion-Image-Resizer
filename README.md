# Stable Diffusion Image Resizer

A web application for resizing and expanding images using the **Stable Diffusion Inpainting** model. It allows you to expand the borders of any image and generate matching background content (outpainting) while perfectly preserving the original image.

## Features
- **Original Preservation:** The original image pixels and quality are strictly preserved during the AI generation.
- **Context Padding:** Uses background blurring to provide better color context to the AI for more accurate outpainting.
- **Offline Mode:** Directly loads the model from a local folder, working entirely offline.
- **Standard Resizing:** Instantly downsizes images using classic scaling if no AI expansion is needed.

---

## 🚀 Installation Guide

Follow these steps in order to run the application smoothly.

### 1. Create a Virtual Environment
To prevent project dependencies from conflicting with other projects on your system, create a virtual environment:

```powershell
# Inside the project directory (via powershell or cmd)
python -m venv venv
```

### 2. Activate the Virtual Environment
You need to activate the virtual environment to start using it:

**Windows (PowerShell):**
```powershell
.\venv\Scripts\activate
```

*(Note: If you get a permission error, you might need to open PowerShell as Administrator and run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force`)*

### 3. Install Required Libraries
While the virtual environment is active (you should see `(venv)` at the beginning of the terminal), install the dependencies:

```powershell
pip install -r requirements.txt
```

---

## 💾 Local Model Installation & Downloading

The `runwayml/stable-diffusion-inpainting` model is used for the AI outpainting process (~5 GB in size).

By default, the model is **automatically downloaded from Hugging Face** and saved to a hidden cache the first time you click the "Generative Fill" button. It reads from the cache rather than re-downloading every time you restart the app.

However, if you want to keep the model **completely inside your project in a local folder** (e.g., to move it to a computer without internet access), follow these steps:

### Option: Download the model into the project (Optional)

1. Create a `models` folder in the main directory.
2. Run the following script in the terminal (while venv is active):

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='runwayml/stable-diffusion-inpainting', local_dir='./models/runwayml/stable-diffusion-inpainting')"
```

When this process finishes, the model files will be inside the `./models/runwayml/stable-diffusion-inpainting` folder. When the application (`ai_model.py`) is launched, it will **first check for the existence of this folder** and run directly from there without trying to download from the internet.

---

## ▶️ Running the Application

To start the application after the setup is complete:

```powershell
# Activate the virtual environment if necessary
.\venv\Scripts\activate

# Start the app
python app.py
```

You will see an address like `Running on local URL:  http://127.0.0.1:7860` in the terminal. You can open this address in your browser to start using the application!
