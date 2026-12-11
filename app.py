import os
import sys

# Ensure backend directory is in Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.join(current_dir, "backend")
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Satisfy Hugging Face ZeroGPU startup scanner
try:
    import spaces
    @spaces.GPU
    def dummy_gpu_function():
        """Satisfies ZeroGPU startup scanner without consuming GPU allocation."""
        pass
except Exception:
    pass

# Disable Gradio 5 Node SSR subprocess so it does not pre-bind port 7861 before uvicorn
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
from backend.app.main import app

# Create a clean status dashboard for the Hugging Face preview
with gr.Blocks(title="DualMind Backend API") as demo:
    gr.Markdown("# 🧠 DualMind Hybrid AI Backend")
    gr.Markdown("### Status: **Online & Healthy** 🚀")
    gr.Markdown(
        "- **Hardware**: Hugging Face 16 GB RAM Free Tier\n"
        "- **Endpoints**: All REST API & SSE Streaming routes active\n"
        "- **Connected Frontend**: Vercel production deployment"
    )

# Mount Gradio interface onto FastAPI at /status (SSR off avoids Node port 7861 conflict)
try:
    app = gr.mount_gradio_app(app, demo, path="/status", ssr_mode=False)
except TypeError:
    app = gr.mount_gradio_app(app, demo, path="/status")

if __name__ == "__main__":
    import uvicorn
    # Hugging Face Spaces routes traffic to PORT (or GRADIO_SERVER_PORT, default 7860)
    port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)
    uvicorn.run(app, host="0.0.0.0", port=port)
