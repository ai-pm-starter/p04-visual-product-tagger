# Hugging Face Space (Docker) for the Visual Product Tagger (P4-09). Free "CPU basic" hardware.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
# CPU-only PyTorch: the default Linux wheel pulls in GPU libraries (several GB) that a CPU Space can't use.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/home/user/.cache/huggingface
COPY --chown=user app ./app
USER user
# Download CLIP at build time, so the first visitor doesn't wait for a 600 MB download.
RUN python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(m); CLIPProcessor.from_pretrained(m)"
EXPOSE 8501
# XSRF/CORS off: Spaces show the app inside an iframe, where Streamlit's upload check otherwise fails.
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", "--browser.gatherUsageStats=false"]
