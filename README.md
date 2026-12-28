

\# TSR OCR V3



CPU-optimized Tamil and English Optical Character Recognition

(OCR) engine developed for the Title Search Report (TSR) project.



\## Developer Information



\- Model Developer: Nithin V S

\- Organization: VDart Academy

\- Role: AIML Intern

\- Intern ID: A2957

\- Version: 3.0.0



\## Overview



TSR OCR V3 is an optimized version of TSR OCR V2,

designed for efficient CPU-based document processing.



The model uses fine-tuned PP-OCRv5 recognition weights

with ONNX Runtime for faster inference without requiring

GPU acceleration or the PaddlePaddle runtime.



\## Key Features



\- Tamil and English text recognition

\- CPU-optimized ONNX inference

\- Text detection and recognition

\- Line-level confidence scores

\- Bounding box coordinates

\- Reading-order reconstruction

\- FastAPI REST API

\- API key authentication

\- Docker deployment support



\## Technical Architecture



Input Image

&#x20;   |

&#x20;   v

Image Preprocessing

&#x20;   |

&#x20;   v

ONNX Text Detection

&#x20;   |

&#x20;   v

Text Region Extraction

&#x20;   |

&#x20;   v

Fine-tuned ONNX Text Recognition

&#x20;   |

&#x20;   v

CTC Decoding and Reading Order

&#x20;   |

&#x20;   v

Structured JSON Response



\## Technology Stack



| Component | Technology |

|---|---|

| Programming Language | Python 3.11 |

| Base Architecture | PP-OCRv5 |

| Inference Runtime | ONNX Runtime |

| Model Precision | FP32 |

| Image Processing | OpenCV |

| Numerical Processing | NumPy |

| API Framework | FastAPI |

| Deployment | Docker |

| Execution Provider | CPU |



\## Performance Benchmark



Evaluation performed on 77 document pages

using the same local CPU-based system.



| Metric | V2 | V3 |

|---|---:|---:|

| Average inference time | 2.683s | 1.505s |

| Median inference time | 2.425s | 1.475s |

| Total processing time | 206.626s | 115.908s |

| P95 latency | 4.032s | 2.153s |

| Model loading time | 1.256s | 0.417s |

| Average confidence | 77.61% | 77.56% |



\### Performance Improvements



\- Average latency reduction: 43.90%

\- Inference speedup: 1.78x

\- Total processing time saved: 90.718 seconds

\- Successful page processing: 77/77



Benchmark timings exclude PDF rendering and network

transfer. Results may vary depending on hardware,

document complexity and system workload.



\## Recognition Evaluation



Both versions were evaluated using 100 text crops,

of which 96 were manually verified and 4 were skipped.



| Metric | V2 | V3 |

|---|---:|---:|

| Verified samples | 96 | 96 |

| Reference characters | 1266 | 1266 |

| Character errors | 0 | 0 |

| Character Error Rate | 0% | 0% |

| Word Error Rate | 0% | 0% |

| Exact match | 100% | 100% |

| Numerical sequence accuracy | 100% | 100% |



V2 and V3 produced identical recognition predictions

across all 100 selected crops.



These results represent a preliminary crop-level

evaluation, not universal document-level accuracy.

Annotations were verified using pre-filled predictions,

and training-data independence has not been established.



\## Optimization Techniques



\- Paddle-to-ONNX model conversion

\- CPU thread optimization

\- ONNX graph optimization

\- Recognition batch-size benchmarking

\- Region-of-interest processing

\- Recognition buffer reuse

\- In-place image normalization

\- Vectorized CTC decoding

\- Input tensor name caching



INT8 quantization was evaluated experimentally.

FP32 was retained because it achieved better latency

in the controlled benchmark on the target CPU.



\## Project Structure



&#x20;   TSR\_OCR\_v3/

&#x20;   |-- app.py

&#x20;   |-- ocr\_engine.py

&#x20;   |-- requirements.txt

&#x20;   |-- Dockerfile

&#x20;   |-- .dockerignore

&#x20;   |-- .gitignore

&#x20;   |-- README.md

&#x20;   |-- onnx\_models/

&#x20;   |   |-- detection.onnx

&#x20;   |   |-- recognition.onnx

&#x20;   |-- recognition/

&#x20;       |-- inference.yml



\## Local Installation



Create a Python 3.11 virtual environment:



&#x20;   py -3.11 -m venv venv

&#x20;   venv\\Scripts\\activate



Install dependencies:



&#x20;   python -m pip install -r requirements.txt



\## Standalone Inference



&#x20;   python -X utf8 ocr\_engine.py test.png



Supply your own authorized test image.



\## Environment Variables



| Variable | Default | Description |

|---|---|---|

| OCR\_THREADS | 2 | CPU inference threads |

| OCR\_DET\_SIZE | 960 | Detection resize target |

| OCR\_API\_KEY | None | Required API authentication key |



Configure a secure API key before deployment.



\## Running the API



Windows CMD:



&#x20;   set OCR\_THREADS=2

&#x20;   set OCR\_DET\_SIZE=960

&#x20;   set OCR\_API\_KEY=YOUR\_SECURE\_API\_KEY



&#x20;   python -m uvicorn app:app --host 127.0.0.1 --port 8001



Swagger documentation:



&#x20;   http://127.0.0.1:8001/docs



\## API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | /health | Service health check |

| POST | /ocr | Image text extraction |

| GET | /docs | Swagger documentation |



\### OCR Request



\- Content type: multipart/form-data

\- File parameter: file

\- Authentication header: x-api-key

\- Maximum file size: 20 MB

\- Maximum image size: 25 million pixels



Example request:



&#x20;   curl -X POST http://127.0.0.1:8001/ocr \\

&#x20;     -H "x-api-key: YOUR\_SECURE\_API\_KEY" \\

&#x20;     -F "file=@test.png"



\### Response Fields



\- text: Extracted document text

\- confidence: Average page confidence

\- lines: Individual text regions and confidence scores

\- elapsed\_seconds: Server-side OCR processing time

\- model: OCR model identifier



\### Local API Benchmark



\- HTTP response: 200 OK

\- Processing time: 1.408 seconds

\- Detected text lines: 39

\- Average confidence: 86.97%



\## Docker Deployment



Build the Docker image:



&#x20;   docker build -t tsr-ocr-v3 .



Run the container:



&#x20;   docker run -d --name tsr-ocr-v3 \\

&#x20;     -p 8001:8001 \\

&#x20;     -e OCR\_API\_KEY=YOUR\_SECURE\_API\_KEY \\

&#x20;     tsr-ocr-v3



The Docker configuration is prepared but requires

Linux container build and deployment verification.



\## Integration with TSR



V3 preserves the existing V2 endpoint paths,

authentication header and request format.



The model identifier has been updated to TSR OCR V3.

Existing backend compatibility must be verified before

replacing the deployed V2 service.



PDF rendering and document workflow orchestration

are handled by the integrating application.



\## Limitations



\- Recognition quality depends on image quality.

\- Handwritten Tamil accuracy has not been validated.

\- Confidence scores are not equivalent to accuracy.

\- Full-page detection accuracy requires further evaluation.

\- Cloud performance depends on allocated CPU resources.



\## Attribution



This project builds upon the PP-OCRv5 architecture

developed by the PaddleOCR team.



Original project:

https://github.com/PaddlePaddle/PaddleOCR



Fine-tuning, ONNX conversion, inference optimization,

benchmarking and API integration were performed by

Nithin V S as part of the VDart Academy internship.



Retain applicable upstream licenses and notices.



\## Release Status



\- Model optimization: Completed

\- Local inference testing: Completed

\- Local API testing: Completed

\- Docker configuration: Prepared

\- Cloud deployment verification: Pending



For authorized internal use, subject to company policy.



