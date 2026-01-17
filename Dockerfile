FROM python:3.10-slim

# System deps
RUN apt update && apt install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    gradio_client \
    python-multipart \
    Pillow \
    requests

# App code write automatically
RUN cat << 'EOF' > app.py
import os, uuid, shutil, requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from gradio_client import Client, handle_file

app = FastAPI(title="AI Fashion Pipeline")

PING_URL = os.getenv("PING_URL")

def ping_system():
    if not PING_URL:
        print("PING_URL not set")
        return
    try:
        r = requests.get(PING_URL, timeout=10)
        print("Ping OK:", r.status_code)
    except Exception as e:
        print("Ping failed:", e)

ping_system()

TIMEOUT = {"timeout": 180.0}

body_client = Client("ahuggingface01/body-genration", httpx_kwargs=TIMEOUT)
tryon_client = Client("ahuggingface01/OmniTry", httpx_kwargs=TIMEOUT)

TMP = "tmp"
os.makedirs(TMP, exist_ok=True)

def download_if_url(p):
    if p.startswith("http"):
        lp = f"{TMP}/{uuid.uuid4()}.png"
        r = requests.get(p)
        open(lp, "wb").write(r.content)
        return lp
    return p

@app.post("/full-transformation/")
def full_transformation(
    face_image: UploadFile = File(...),
    clothing_image: UploadFile = File(...),
    height_ft: float = Form(5.5),
    body_type: str = Form("fat"),
    clothing_class: str = Form("top clothes")
):
    uid = uuid.uuid4().hex
    face = f"{TMP}/face_{uid}.png"
    cloth = f"{TMP}/cloth_{uid}.png"

    open(face, "wb").write(face_image.file.read())
    open(cloth, "wb").write(clothing_image.file.read())

    try:
        body = body_client.predict(
            face_image=handle_file(face),
            body_type=body_type,
            height_ft=height_ft,
            api_name="/generate_vton_final"
        )
        body = download_if_url(body)

        final = tryon_client.predict(
            person_image=handle_file(body),
            object_image=handle_file(cloth),
            object_class=clothing_class,
            steps=20,
            guidance_scale=30,
            seed=-1,
            api_name="/generate"
        )
        final = download_if_url(final)
        return FileResponse(final, media_type="image/png")

    finally:
        for p in [face, cloth, body]:
            if p and os.path.exists(p):
                os.remove(p)

@app.get("/ping-system")
def ping():
    return {"status": "alive"}
EOF

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
