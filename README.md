# nexus-npu

A Rust library for running local OpenVINO models in isolated workers. Developed for Intel AI Boost on Windows x64. No local web server or Nexus installation is needed.

## Quick start

Install a compatible Intel NPU driver and use a CPython 3.12 x64 environment with the packages pinned in [requirements.txt](requirements.txt). The supplied Windows Nexus desktop package bundles its own interpreter. The standalone crate does not contain Intel binaries or model weights.

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
$env:NEXUS_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
```

```toml
[dependencies]
nexus-npu = { git = "https://github.com/luen-eth/nexus-npu", tag = "v0.1.2", features = ["embedding"] }
```

```rust
use nexus_npu::{Runtime, Task};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = Runtime::default();
    println!("{}", runtime.probe()?);
    let mut model = runtime.load("bge-base-en-v1.5-int8-ov", Task::Embedding, "NPU")?;
    let vectors = model.embed(&["hello", "world"])?;
    println!("{} dimensions", vectors[0].len());
    model.unload();
    Ok(())
}
```

## Interface

Each session owns a subprocess running the bundled bridge source against OpenVINO and GenAI Python bindings. The process uses isolated interpreter mode and communicates over anonymous pipes. Use a trusted interpreter and trusted local model files. The worker runs with the same permissions as your app. Model loading and inference block the calling thread. Move sessions to dedicated threads when driving an event loop. Release memory by dropping the session. Use the stream callback to cancel generation.

| Feature | Task | Input to infer | Result |
| --- | --- | --- | --- |
| Core | Tensor | inputs keyed by port name | outputs in model order |
| llm | Chat | prompt or messages and max_tokens | text and native token count when available |
| embedding | Embedding | input string or array | vectors |
| audio | Whisper | audio as base64 PCM16 WAV | text |
| audio | Speech | input string | base64 WAV, model-dependent |
| vision | Detect | image as base64 JPEG or PNG | YOLOv8 COCO objects with pixel boxes |
| vision | Image | prompt | base64 PNG, 512 square |
| vision + llm | Vlm | prompt and image | text |

Use CPU, NPU or GPU explicitly. HYBRID uses HETERO:NPU,CPU for runtime graphs and CPU text encoding, NPU denoising and CPU decoding for image generation. GPU here means the OpenVINO GPU plugin. Device names for compiled graphs come from EXECUTION_DEVICES. GenAI reports explicit pipeline targets and the NPU memory counter is diagnostic, not a per-layer trace. No implicit fallback is requested. The device_source field distinguishes these cases. For a single-input Tensor graph with only a dynamic batch axis, explicit NPU mode fixes the batch size to one. A first compile can take several minutes. NPU chat defaults to 512 prompt tokens and at least 128 response slots, embeddings to 128 input tokens. Model support varies by hardware, shape, precision and driver.

## Hardware verification

Run `cargo test --all-features` for offline tests. Run `cargo run --release --features full --example verify -- PATH_TO_FIXTURES` for the device suite. The following files are supplied by the tester under their respective licenses.

| Local path | Source |
| --- | --- |
| bge-base-en-v1.5-int8-ov | [OpenVINO](https://huggingface.co/OpenVINO/bge-base-en-v1.5-int8-ov/tree/9a76c2f2cf23bb2fd4a20469a5170cb7ebe0d5d2) |
| whisper-base-fp16-ov | [OpenVINO](https://huggingface.co/OpenVINO/whisper-base-fp16-ov/tree/84fbe975a79a8c996fd32c036558f29e2db6670f) |
| LFM2.5-1.2B-Instruct-int4-gq-ov | [OpenVINO](https://huggingface.co/OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov/tree/dd87f45890fa1a06efae5c69a6770deb5749ec5a) |
| yolov8n.onnx | [webml](https://huggingface.co/webml/yolov8n/tree/85bc8d7ab30d4065a41909d756c42819b67b4388/onnx) |
| bus.jpg | [Ultralytics sample](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg) |
| jfk.wav | [whisper.cpp sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav) |

Windows 11 with Core Ultra 5 245KF, Intel AI Boost driver 32.0.100.5600 and OpenVINO 2026.5.1 passed the four example tasks, including retaining an embedding session while unloading a detector. Experimental tests also produced a WAV with SpeechT5 on CPU, a correct bus description with Qwen3-VL on CPU and a 512 x 512 PNG with Stable Diffusion 1.5 INT8 on both CPU and HYBRID. The image pipeline uses CPU decoding because the tested non-Intel GPU failed to build that stage. Weights are not distributed here.

Apache-2.0. Third-party models and runtimes retain their own licenses.
