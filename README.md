
# TSR OCR V3

### Fine-Tuned Tamil & English OCR | ONNX Runtime | CPU-Optimized Document Intelligence

---

## Model Developer

| Information | Details |
|-------------|---------|
| **Name** | Nithin V S |
| **Organization** | VDart Academy |
| **Role** | AI/ML Intern |
| **Intern ID** | A2957 |
| **Email** | [nithinsakthivel2107@gmail.com](mailto:nithinsakthivel2107@gmail.com) |
| **Model Version** | 3.0.0 |

---

## Project Overview

**TSR OCR V3** is a CPU-optimized, bilingual Optical Character Recognition (OCR) system developed for efficient document digitization and automated text extraction within the Title Search Report (TSR) verification workflow.

Built on the **PaddleOCR PP-OCRv5 architecture**, V3 extends the fine-tuned recognition capabilities of TSR OCR V2 through ONNX model conversion, inference pipeline optimization, and CPU resource management.

The system utilizes **ONNX Runtime** to achieve faster document processing without requiring dedicated GPU hardware or the PaddlePaddle inference runtime.

Compared to V2, TSR OCR V3 achieves a **43.90% reduction in average inference latency** and a **1.78x inference speedup** across a controlled benchmark of 77 document pages, while maintaining comparable recognition confidence and identical recognition predictions on the selected text crops.

The system provides structured JSON output, text localization, reading-order reconstruction, confidence scores, REST API integration, and Docker deployment support.

## Model Overview

| Parameter | Specification |
|-----------|---------------|
| Base Architecture | PaddleOCR PP-OCRv5 |
| Detection Model | PP-OCRv5 Mobile Detection — ONNX |
| Recognition Model | Custom Fine-Tuned Recognition — ONNX |
| Supported Languages | Tamil and English |
| Inference Runtime | ONNX Runtime |
| Model Precision | FP32 |
| Programming Language | Python 3.11 |
| API Framework | FastAPI |
| Execution Provider | CPU |
| Deployment Support | Docker |
| Output Format | JSON |
| Previous Version | TSR OCR V2 |

## Key Features

- Bilingual Tamil and English text recognition.
- CPU-optimized ONNX model inference.
- Automatic text detection and localization.
- Custom fine-tuned recognition model.
- Line-level confidence scores.
- Text bounding box coordinates.
- Reading-order reconstruction.
- Structured JSON response.
- GPU-independent inference.
- Reduced model loading and processing latency.
- API key-based authentication.
- REST API integration support.
- Docker deployment support.
- Designed for TSR document verification workflows.

## System Architecture

```text
Input Document Image
        |
        v
Image Preprocessing
        |
        v
ONNX Text Detection
        |
        v
Text Region Extraction
        |
        v
Fine-Tuned ONNX Text Recognition
        |
        v
CTC Decoding
        |
        v
Reading-Order Reconstruction
        |
        v
Structured JSON Output
        |
        v
FastAPI / TSR Integration
```

## Development Contributions

- OCR model research, evaluation, and optimization.
- Conversion of fine-tuned PaddleOCR models to ONNX.
- ONNX Runtime inference pipeline development.
- CPU thread configuration and performance optimization.
- Recognition batch-size evaluation and benchmarking.
- Image preprocessing and memory usage optimization.
- Vectorized CTC decoding implementation.
- Comparative performance benchmarking of V2 and V3.
- Character-level and word-level recognition evaluation.
- FastAPI development and API compatibility testing.
- Docker deployment configuration.
- Technical documentation for TSR integration.

## Performance Benchmark

### Benchmark Configuration

Performance evaluation was conducted on 77 document pages using the same local CPU-based system for both TSR OCR V2 and TSR OCR V3.

### V2 vs V3 Performance Comparison

| Metric | TSR OCR V2 | TSR OCR V3 |
|--------|-----------:|-----------:|
| Average Inference Time | 2.683 s | 1.505 s |
| Median Inference Time | 2.425 s | 1.475 s |
| Total Processing Time | 206.626 s | 115.908 s |
| P95 Latency | 4.032 s | 2.153 s |
| Model Loading Time | 1.256 s | 0.417 s |
| Average Confidence | 77.61% | 77.56% |

### Performance Improvements

| Metric | Improvement |
|--------|-------------|
| Average Latency Reduction | **43.90%** |
| Inference Speedup | **1.78x** |
| Total Processing Time Saved | **90.718 seconds** |
| Model Loading Time Reduction | **66.80%** |
| Successful Page Processing | **77/77** |

### Benchmark Notes

- Both versions were evaluated using the same local CPU-based system.
- Benchmark timings exclude PDF rendering and network transfer.
- Performance may vary depending on hardware configuration, image resolution, document complexity, and system workload.
- Model confidence should not be interpreted as measured OCR accuracy.

## Recognition Evaluation

### Evaluation Methodology

Both TSR OCR V2 and TSR OCR V3 were evaluated using 100 selected text crops.

Of the selected samples, 96 were manually verified and 4 were excluded from reference-based evaluation.

### Recognition Performance Comparison

| Metric | TSR OCR V2 | TSR OCR V3 |
|--------|-----------:|-----------:|
| Verified Samples | 96 | 96 |
| Reference Characters | 1,266 | 1,266 |
| Character Errors | 0 | 0 |
| Character Error Rate (CER) | 0% | 0% |
| Word Error Rate (WER) | 0% | 0% |
| Exact Match | 100% | 100% |
| Numerical Sequence Accuracy | 100% | 100% |

### Recognition Evaluation Findings

V2 and V3 produced identical recognition predictions across all 100 selected text crops.

The evaluation indicates that ONNX conversion and inference optimization preserved recognition behavior on the selected samples.

### Evaluation Limitations

- These results represent a preliminary crop-level evaluation.
- The reported results do not establish universal document-level OCR accuracy.
- Reference annotations were verified using pre-filled model predictions.
- Training-data independence has not been established.
- Additional independent dataset-level evaluation is required to establish generalization performance.

## Optimization Techniques

| Optimization | Purpose |
|--------------|---------|
| Paddle-to-ONNX Conversion | Enable ONNX Runtime inference |
| CPU Thread Optimization | Improve CPU resource utilization |
| ONNX Graph Optimization | Improve computational efficiency |
| Recognition Batch-Size Benchmarking | Identify efficient batch configurations |
| Region-of-Interest Processing | Reduce unnecessary image processing |
| Recognition Buffer Reuse | Reduce repeated memory allocation |
| In-Place Image Normalization | Minimize intermediate memory operations |
| Vectorized CTC Decoding | Improve text decoding efficiency |
| Input Tensor Name Caching | Reduce repeated runtime lookups |

### Model Precision Selection

INT8 quantization was evaluated experimentally as part of the model optimization process.

FP32 precision was retained because it achieved better inference latency in the controlled benchmark on the target CPU.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python 3.11 | Core development |
| PaddleOCR | Base OCR architecture |
| PP-OCRv5 | Text detection and recognition |
| ONNX | Model representation |
| ONNX Runtime | CPU-optimized model inference |
| OpenCV | Image preprocessing |
| NumPy | Numerical and tensor processing |
| FastAPI | REST API development |
| Uvicorn | ASGI application server |
| Swagger UI | Interactive API documentation |
| Docker | Containerized deployment |
| JSON | Structured OCR output |

## Project Structure

```text
TSR_OCR_v3/
|
|-- app.py
|-- ocr_engine.py
|-- requirements.txt
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- README.md
|
|-- onnx_models/
|   |-- detection.onnx
|   |-- recognition.onnx
|
|-- recognition/
    |-- inference.yml
```

## Installation

### Prerequisites

- Python 3.11
- Python Package Manager (pip)
- CPU-based execution environment
- Docker (optional, for containerized deployment)

### Step 1: Create a Virtual Environment

**Windows:**

```cmd
py -3.11 -m venv venv
```

**Linux:**

```bash
python3.11 -m venv venv
```

### Step 2: Activate the Virtual Environment

**Windows:**

```cmd
venv\Scripts\activate
```

**Linux:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## Standalone Inference

Run the OCR engine directly using an input image:

```bash
python -X utf8 ocr_engine.py test.png
```

The OCR engine processes the input image using the ONNX detection and fine-tuned recognition models.

Supply your own authorized test image for inference.

## Environment Configuration

| Environment Variable | Default Value | Description |
|----------------------|---------------|-------------|
| `OCR_THREADS` | 2 | CPU inference threads |
| `OCR_DET_SIZE` | 960 | Detection resize target |
| `OCR_API_KEY` | None | Required API authentication key |

Configure a strong and secure API key before deployment.

CPU thread count and detection size can be adjusted based on available hardware resources and application requirements.

## API Configuration

TSR OCR V3 provides a REST API through FastAPI, enabling integration with external applications and existing TSR document processing workflows.

### Step 1: Configure Environment Variables

**Windows CMD:**

```cmd
set OCR_THREADS=2
set OCR_DET_SIZE=960
set OCR_API_KEY=YOUR_SECURE_API_KEY
```

**Linux:**

```bash
export OCR_THREADS=2
export OCR_DET_SIZE=960
export OCR_API_KEY=YOUR_SECURE_API_KEY
```

Replace `YOUR_SECURE_API_KEY` with an appropriate API key.

### Step 2: Start the API Server

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

### Step 3: Access Swagger Documentation

[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

Swagger UI provides an interactive interface for testing available API endpoints.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check OCR service health |
| POST | `/ocr` | Extract text from an uploaded image |
| GET | `/docs` | Access Swagger API documentation |

### OCR Request Configuration

| Parameter | Value |
|-----------|-------|
| Request Method | POST |
| Content Type | multipart/form-data |
| Upload Field | `file` |
| Authentication Header | `x-api-key` |
| Maximum File Size | 20 MB |
| Maximum Image Size | 25 million pixels |

### Example API Request

```bash
curl -X POST "http://127.0.0.1:8001/ocr" \
  -H "x-api-key: YOUR_SECURE_API_KEY" \
  -F "file=@test.png"
```

The above command uses Bash syntax.

### API Response Fields

| Field | Description |
|-------|-------------|
| `text` | Extracted document text |
| `confidence` | Average page confidence |
| `lines` | Individual text regions and confidence scores |
| `elapsed_seconds` | Server-side OCR processing time |
| `model` | OCR model identifier |

### Local API Benchmark

| Metric | Result |
|--------|--------|
| HTTP Response | 200 OK |
| Processing Time | 1.408 seconds |
| Detected Text Lines | 39 |
| Average Confidence | 86.97% |

These results are from a single local API test and may vary depending on the input document and system configuration.

## Docker Deployment

TSR OCR V3 includes Docker configuration to support containerized deployment.

### Step 1: Build the Docker Image

```bash
docker build -t tsr-ocr-v3 .
```

### Step 2: Run the Docker Container

```bash
docker run -d --name tsr-ocr-v3 \
  -p 8001:8001 \
  -e OCR_API_KEY=YOUR_SECURE_API_KEY \
  tsr-ocr-v3
```

### Step 3: Verify Service Health

```bash
curl http://127.0.0.1:8001/health
```

### Step 4: Access API Documentation

[http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

The Docker configuration is prepared but requires Linux container build and deployment verification.

## Integration with TSR

TSR OCR V3 is designed to support integration with the existing TSR document verification workflow while preserving the API interface used by TSR OCR V2.

### API Compatibility

| Component | Compatibility |
|-----------|---------------|
| API Endpoint Paths | Preserved |
| Authentication Header | Preserved |
| Request Format | Preserved |
| Image Upload Field | Preserved |
| Model Identifier | Updated to TSR OCR V3 |
| Inference Runtime | Migrated to ONNX Runtime |

Existing backend compatibility must be verified before replacing the deployed V2 service.

PDF rendering, document workflow orchestration, and downstream verification are handled by the integrating application.

## Application Scope

TSR OCR V3 is designed to support:

- Tamil and English document digitization.
- Title Search Report document verification.
- Automated text extraction.
- CPU-based document processing pipelines.
- Structured data extraction.
- Backend verification system integration.
- Resource-efficient OCR service deployment.

## Current Limitations

- Recognition quality depends on input image quality.
- Handwritten Tamil recognition accuracy has not been validated.
- Confidence scores are not equivalent to measured OCR accuracy.
- Full-page text detection accuracy requires further evaluation.
- Independent dataset-level recognition evaluation is required.
- PDF rendering is handled by the integrating application.
- Cloud performance depends on allocated CPU resources and system workload.
- Linux container deployment requires verification.

## Deployment Status

| Development Stage | Status |
|-------------------|--------|
| Base Model Fine-Tuning | Completed |
| Paddle-to-ONNX Conversion | Completed |
| CPU Inference Optimization | Completed |
| Recognition Pipeline Optimization | Completed |
| Performance Benchmarking | Completed |
| Preliminary Recognition Evaluation | Completed |
| Local Inference Testing | Completed |
| FastAPI Development | Completed |
| Local API Testing | Completed |
| Docker Configuration | Prepared |
| Linux Container Verification | Pending |
| Cloud Deployment Verification | Pending |
| TSR Backend Compatibility Verification | Pending |

## Security Considerations

For production deployment:

- Use a strong and secure API key.
- Store sensitive credentials in environment variables.
- Avoid committing API keys to version control.
- Use HTTPS for secure external communication.
- Restrict API access through private networking where applicable.
- Enforce file-size and image-resolution limits.
- Validate uploaded files before processing.
- Process only authorized documents.
- Follow organizational data privacy and security requirements.
- Monitor CPU utilization and service performance.

## Acknowledgments

Special thanks to the **PaddleOCR and PaddlePaddle development teams**, researchers, and open-source contributors for providing the PP-OCRv5 architecture, pretrained models, training frameworks, and technical resources that made this project possible.

Additional acknowledgment is extended to the **ONNX and ONNX Runtime development teams** and their open-source contributors for providing the model interoperability and inference technologies that enabled CPU-based optimization.

The contributions of these open-source communities provided the technical foundation for the development and optimization of TSR OCR V3.

## Attribution and Licensing

### Upstream Project

| Information | Details |
|-------------|---------|
| Original Project | PaddleOCR |
| Base Architecture | PP-OCRv5 |
| Original Developers | PaddlePaddle Authors and Contributors |
| Upstream Repository License | Apache License 2.0 |

- **Official Repository:** https://github.com/PaddlePaddle/PaddleOCR
- **Official License:** https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE
- **Apache License 2.0:** https://www.apache.org/licenses/LICENSE-2.0

### Additional Open-Source Technologies

| Project | Purpose | Upstream Repository |
|---------|---------|---------------------|
| ONNX | Model representation and interoperability | https://github.com/onnx/onnx |
| ONNX Runtime | Optimized model inference | https://github.com/microsoft/onnxruntime |
| OpenCV | Image processing | https://github.com/opencv/opencv |
| NumPy | Numerical processing | https://github.com/numpy/numpy |
| FastAPI | REST API framework | https://github.com/fastapi/fastapi |
| Uvicorn | ASGI application server | https://github.com/encode/uvicorn |

All third-party software components remain subject to their respective licenses and copyright notices.

### Copyright and Third-Party Components

The original PP-OCRv5 architecture, pretrained models, and upstream software components are credited to their respective developers and copyright holders.

Applicable upstream copyright notices, license terms, and attribution requirements must be retained. Where required, copies of applicable licenses and NOTICE files must accompany redistributed components.

Modified upstream files must be identified in accordance with applicable license requirements.

Model conversion to ONNX does not remove applicable licensing or attribution obligations associated with the original model.

The licenses of individual pretrained model weights and third-party dependencies must also be respected.

### Custom Development

The TSR-specific dataset preparation, model fine-tuning, ONNX conversion, CPU inference optimization, recognition pipeline development, comparative performance benchmarking, FastAPI integration, Docker configuration, and technical documentation were carried out by Nithin V S during the AI/ML internship at VDart Academy.

The Apache License 2.0 applicable to the upstream PaddleOCR repository does not automatically establish the licensing terms of all TSR-specific components.

The use and distribution of TSR-specific components are subject to applicable company policies, intellectual property rights, and third-party licensing requirements.

This project is intended for authorized internal use, subject to company policy.

## Developer Acknowledgment

TSR OCR V3 was developed and optimized by **Nithin V S**, AI/ML Intern at **VDart Academy**, as part of the Title Search Report (TSR) document verification project.

The development work includes model fine-tuning, ONNX conversion, CPU inference optimization, recognition pipeline development, comparative performance benchmarking, recognition evaluation, API development, and technical documentation.

---

**TSR OCR V3 | VDart Academy**

Developed by Nithin V S | Intern ID: A2957

Built upon PaddleOCR PP-OCRv5 and optimized using ONNX Runtime.
