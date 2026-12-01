# AI Video Sentiment & Emotion Analysis

An end-to-end multimodal deep learning system for classifying emotions and sentiments in video content using text, audio, and visual features. The project combines a custom PyTorch model, AWS SageMaker training and inference, and a full-stack Next.js application with a developer-facing REST API.

The system analyzes individual speech segments rather than assigning a single classification to an entire video. Each segment is returned with its transcript, timestamps, predicted emotions and sentiments, and associated model confidence scores. The web application also presents an aggregate summary of the segment-level predictions.

## Features

- Multimodal feature extraction using BERT, 3D ResNet-18, and a 1D convolutional neural network.
- Shared feature fusion and separate classification heads for seven emotions and three sentiments.
- Training and evaluation pipeline using the Multimodal EmotionLines Dataset (MELD).
- GPU-based training and model deployment scripts for AWS SageMaker.
- Automated speech transcription and timestamp-based video segmentation using OpenAI Whisper.
- Web application with video uploads, transcript visualization, and confidence scores.
- REST API with per-user API keys generated from 24 cryptographically random bytes, a default quota of 10,000 inference requests per 30-day period, and file ownership checks.
- Direct uploads to Amazon S3 using presigned URLs.
- PostgreSQL-backed user accounts, API keys, quotas, and video metadata through Prisma ORM.
- Independent environment configuration for the machine learning and web application components.

## Technology Stack

| Category | Technologies |
| --- | --- |
| Languages | Python, TypeScript, JavaScript |
| Machine learning | PyTorch, TorchVision, TorchAudio, scikit-learn |
| Natural language processing | BERT, Hugging Face Transformers |
| Computer vision | 3D ResNet-18, OpenCV |
| Audio processing | 1D CNN, Mel spectrograms, FFmpeg |
| Speech recognition | OpenAI Whisper |
| Training monitoring | TensorBoard |
| Frontend | Next.js, React, Tailwind CSS |
| Backend | Next.js API routes, Node.js, REST APIs |
| Database | PostgreSQL, Prisma ORM |
| Authentication | Auth.js (NextAuth.js), bcrypt, API keys |
| Cloud infrastructure | AWS SageMaker, Amazon S3, AWS IAM, Boto3, AWS SDK for JavaScript |
| Configuration and validation | python-dotenv, Zod |

## System Architecture

This project is organized as a monorepo with two independently deployable components:

1. **Machine learning:** dataset preprocessing, model training, evaluation, and SageMaker inference.
2. **Web application:** user authentication, video uploads, API access, and visualization of model predictions.

The web application communicates with the model through AWS services rather than importing the Python code directly.

```mermaid
flowchart TD
    subgraph ML[Machine Learning Pipeline]
        A[MELD Dataset in S3] --> B[SageMaker Training Job]
        B --> C[Trained PyTorch Model Artifact]
        C --> D[Model Artifact in S3]
        D --> E[SageMaker Inference Endpoint]
    end

    subgraph Web[Web Application]
        F[User or API Client] --> G[Next.js Application and REST API]
        G <--> H[(PostgreSQL Database)]
        G --> I[Presigned Upload URL]
        I --> F
        G -->|Invoke endpoint| E
        E -->|JSON predictions| G
    end

    F -->|Upload video| J[Amazon S3 Video Storage]
    J -->|Retrieve video| E
```

## Model Architecture

The model uses three modality-specific encoders to extract complementary information from each video segment.

| Modality | Encoder | Input | Output |
| --- | --- | --- | --- |
| Text | Pretrained BERT (`bert-base-uncased`) with linear projection | Tokenized transcript | 128 features |
| Video | Pretrained 3D ResNet-18 with a replacement projection head | Sequence of video frames | 128 features |
| Audio | 1D CNN with convolution, pooling, and projection layers | Mel spectrogram | 128 features |

The three feature vectors are concatenated into a 384-dimensional representation. A fully connected fusion layer reduces this representation to 256 dimensions using batch normalization, ReLU activation, and dropout. Two classification heads then predict emotion and sentiment from the shared representation.

```mermaid
flowchart TD
    T[Text transcript] --> TE[BERT encoder]
    V[Video frames] --> VE[3D ResNet-18]
    A[Mel spectrogram] --> AE[1D CNN]
    TE --> T128[128 text features]
    VE --> V128[128 visual features]
    AE --> A128[128 audio features]
    T128 --> C[Concatenate: 384 features]
    V128 --> C
    A128 --> C
    C --> F[Fusion layer: 256 features]
    F --> EC[Emotion classification head]
    F --> SC[Sentiment classification head]
    EC --> E[7 emotion classes]
    SC --> S[3 sentiment classes]
```

### Classification Labels

| Task | Classes |
| --- | --- |
| Emotion | Anger, disgust, fear, joy, neutral, sadness, surprise |
| Sentiment | Negative, neutral, positive |

### Data Preprocessing

| Modality | Processing |
| --- | --- |
| Text | BERT tokenization with padding or truncation to 128 tokens; input IDs and attention masks |
| Video | Extract the first 30 frames, resize to 224 × 224 pixels, scale pixel values, and zero-pad shorter clips |
| Audio | Extract a 16 kHz mono waveform with FFmpeg, compute a 64-band Mel spectrogram, normalize, and pad or truncate to 300 time steps |

## Dataset

The training pipeline uses the [Multimodal EmotionLines Dataset (MELD)](https://affective-meld.github.io/), which contains approximately 13,000 annotated utterances from over 1,300 dialogues in the television series *Friends*.

Each utterance includes a text transcript, audio and visual information, an emotion label, and a sentiment label. The dataset provides separate training, development, and test splits.

The custom PyTorch dataset and data loaders are implemented in [`meld_dataset.py`](video-sentiment-model-training/training/meld_dataset.py). See the [dataset documentation](video-sentiment-model-training/dataset/README.txt) for additional information and citation details.

The dataset files are not included in this repository and must be obtained separately.

## Model Training and Evaluation

The training pipeline uses multi-task classification with separate weighted cross-entropy losses for emotion and sentiment. It includes inverse-frequency class weighting, label smoothing, dropout, weight decay, and a validation-loss-based learning rate scheduler. The BERT and ResNet backbones are frozen; the audio convolutional layers are also frozen in the current implementation, while projection, fusion, and classification layers are trainable.

### SageMaker Training Configuration

| Parameter | Configuration |
| --- | --- |
| Framework | PyTorch 2.5.1 |
| Python | 3.11 |
| Instance | `ml.g5.xlarge` |
| Instance count | 1 |
| Batch size | 32 |
| Epochs | 25 |
| Optimizer | Adam |
| Learning rate | Parameter-group-specific rates |
| Scheduler | ReduceLROnPlateau |
| Loss | Weighted cross-entropy for both classification tasks |
| Label smoothing | 0.05 |
| Weight decay | 0.00001 |

The training script evaluates validation loss during training and saves the model checkpoint with the lowest validation loss as `model.pth`. It also runs a test-set evaluation after the training loop. TensorBoard and structured logs track loss, accuracy, and precision for both classification tasks, as well as GPU memory usage through console output.

### Reported Model Performance

The following accuracy results were reported in the [original project tutorial](https://www.youtube.com/watch?v=Myo5kizoSk0) after 25 epochs of training on MELD. Two configurations were compared: training without a class imbalance correction and training with class weighting.

| Classification task | Number of classes | Uniform random-guess baseline | Without class weighting | With class weighting |
| --- | ---: | ---: | ---: | ---: |
| Emotion | 7 | 14.3% | 62% | 49% |
| Sentiment | 3 | 33.3% | 68% | 65% |

The class-weighted configuration, which is implemented in this repository, achieved a reported accuracy of **49% for emotion classification** and **65% for sentiment classification**.

#### Effect of Class Imbalance Correction

- Without class weighting, the model can achieve higher overall accuracy by favoring frequently occurring labels such as `neutral`.
- Inverse-frequency class weighting increases the contribution of less common labels to the training loss.
- The tutorial reports improved recognition of minority classes, including the `surprise` emotion and `positive` sentiment, despite the reduction in overall accuracy.
- The weighted model trades 13 percentage points of emotion accuracy and 3 percentage points of sentiment accuracy for the reported improvement in minority-class recognition.
- The random-guess baselines assume uniform selection among the available labels. They are not majority-class baselines.

These are tutorial-reported results, not independently reproduced measurements from the current repository. Training logs, trained model weights, and per-class precision, recall, or F1 scores are not included, so the minority-class improvement cannot be quantified here. The current test evaluation uses the final in-memory model, not a reloaded best-validation checkpoint.

## Inference Pipeline

The deployed model is designed to run behind a SageMaker real-time inference endpoint.

1. The web application requests a presigned S3 upload URL and uploads a video.
2. The inference API checks the API key, file ownership, analysis status, and request quota before invoking SageMaker.
3. The inference handler downloads the video from Amazon S3.
4. OpenAI Whisper (base model) transcribes the speech and generates timestamps.
5. FFmpeg extracts individual video segments based on the transcription timestamps.
6. Text, video, and audio features are prepared and passed to the multimodal model.
7. Softmax converts classifier outputs into probabilities. The three highest-scoring emotions and all three ranked sentiments are returned for each segment.
8. The web application displays the timestamped predictions, transcripts, and aggregate summaries.

```mermaid
flowchart LR
    A[Video in S3] --> B[Whisper transcription]
    B --> C[Timestamp-based segmentation]
    C --> D[Multimodal preprocessing]
    D --> E[PyTorch model]
    E --> F[Emotion and sentiment predictions]
    F --> G[JSON response]
```

## Web Application and REST API

The Next.js application provides user registration and login, video upload and analysis, per-segment confidence scores, overall emotion and sentiment summaries, API key access, and request-quota tracking.

PostgreSQL stores user accounts, authentication-related records, API keys, usage quotas, and uploaded video metadata. Video content is stored in S3 rather than the relational database. The inference response is returned to the client; the current implementation marks videos as analyzed but does not persist prediction results in the database.

### API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/upload-url` | Generate a presigned S3 URL and register an uploaded video key |
| `PUT` | Presigned S3 URL | Upload video bytes directly to S3 |
| `POST` | `/api/sentiment-inference` | Invoke the model for a registered video |

Both application API endpoints require a bearer API key. The upload endpoint accepts `.mp4`, `.mov`, and `.avi` extensions and generates a URL valid for one hour. MP4 is recommended for initial testing.

### Usage Limits and Quota Management

API usage is tracked per user in the PostgreSQL-backed `ApiQuota` model. The authenticated dashboard displays the number of requests used, the maximum request allowance, and a usage progress bar.

| Metric | Configuration |
| --- | --- |
| Default inference request quota | 10,000 requests per user |
| Quota period | 30 days |
| Quota reset | On an eligible inference request after 30 days have elapsed |
| Usage per inference attempt | 1 request, deducted before invoking SageMaker |
| Upload URL validity | 3,600 seconds (1 hour) |
| Quota exceeded response | HTTP `429` |

- `requestsUsed` stores the number of requests consumed during the current quota period.
- `maxRequests` stores the maximum request allowance and defaults to 10,000.
- `lastResetDate` stores the date of the last quota reset.
- When 30 days have elapsed, the next eligible inference request resets the usage counter to one and updates the reset date.
- When the quota is exhausted, the inference API returns `429` with a `Monthly quota exceeded` error.
- Generating an upload URL does not consume an inference request. Inference attempts that fail after quota deduction are currently counted.

Implementation: [`quota.ts`](web-app/src/lib/quota.ts) and [`schema.prisma`](web-app/prisma/schema.prisma).

### API Authentication

Each user receives an individual secret API key at registration. The key is available in the authenticated dashboard and is used to authorize requests from the web application or external API clients.

| Authentication property | Implementation |
| --- | --- |
| Key generation | Node.js `crypto.randomBytes(24)` |
| Random key material | 24 bytes (192 bits) |
| Encoding | Hexadecimal (48 characters) |
| Key format | `sa_live_` prefix followed by 48 hexadecimal characters |
| Total key length | 56 characters |
| Key uniqueness | Database unique constraint on `ApiQuota.secretKey` |
| Authorization scheme | Bearer token in the `Authorization` header |
| Missing or invalid key | HTTP `401 Unauthorized` |
| Access to another user's video | HTTP `403 Forbidden` |

```http
Authorization: Bearer YOUR_API_KEY
```

- During registration, the server generates the API key and creates an associated quota record.
- Each application API endpoint extracts the key from the `Authorization` header and looks it up in the database.
- The inference endpoint additionally checks video ownership and whether the video has already been analyzed.
- Password-based website authentication is handled separately by Auth.js, with passwords hashed using bcrypt.
- API keys must be kept private and transmitted over HTTPS in production. The current implementation stores the key itself in the database; hashed key storage and key rotation would further improve security.

Implementation: [`auth.ts`](web-app/src/actions/auth.ts), [`upload-url/route.ts`](web-app/src/app/api/upload-url/route.ts), and [`sentiment-inference/route.ts`](web-app/src/app/api/sentiment-inference/route.ts).

### Example API Usage

The examples assume the application is running at `http://localhost:3000` and the AWS inference endpoint is configured.

**1. Request an upload URL**

```bash
curl -X POST http://localhost:3000/api/upload-url \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"fileType": ".mp4"}'
```

The response contains `url`, `fileId`, `fileType`, and `key`. Save the returned URL and key for the next requests.

**2. Upload the video**

```bash
curl -X PUT "PRESIGNED_UPLOAD_URL" \
  -H "Content-Type: video/mp4" \
  --data-binary @video.mp4
```

**3. Analyze the video**

```bash
curl -X POST http://localhost:3000/api/sentiment-inference \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"key": "YOUR_FILE_KEY"}'
```

### Example Response

The following response illustrates the API structure. The scores are synthetic examples, not measured model results.

```json
{
  "analysis": {
    "utterances": [
      {
        "start_time": 0.0,
        "end_time": 3.2,
        "text": "That is great news!",
        "emotions": [
          { "label": "joy", "confidence": 0.78 },
          { "label": "surprise", "confidence": 0.14 },
          { "label": "neutral", "confidence": 0.04 }
        ],
        "sentiments": [
          { "label": "positive", "confidence": 0.90 },
          { "label": "neutral", "confidence": 0.08 },
          { "label": "negative", "confidence": 0.02 }
        ]
      }
    ]
  }
}
```

Emotion scores for the omitted classes are not returned, so the three displayed emotion scores need not sum to one. The web application summarizes classes by averaging their returned scores across segments in which they appear.

## Repository Structure

```text
AI-video-sentiment-model/
├── video-sentiment-model-training/
│   ├── .env.example
│   ├── requirements.txt           # Local AWS launcher dependencies
│   ├── train_sagemaker.py         # Launches SageMaker training job
│   ├── dataset/
│   │   └── README.txt             # MELD dataset documentation
│   ├── training/
│   │   ├── models.py              # Model architecture and trainer
│   │   ├── meld_dataset.py        # Dataset loading and preprocessing
│   │   ├── train.py               # Training and evaluation entry point
│   │   ├── install_ffmpeg.py      # FFmpeg setup
│   │   ├── count_parameters.py
│   │   ├── test_logging.py
│   │   └── requirements.txt       # Training container dependencies
│   └── deployment/
│       ├── deploy_endpoint.py     # Provisions SageMaker endpoint
│       ├── inference.py           # Inference and video processing
│       ├── models.py              # Inference model architecture
│       └── requirements.txt       # Inference container dependencies
├── web-app/
│   ├── .env.example
│   ├── package.json
│   ├── package-lock.json
│   ├── next.config.js
│   ├── prisma/
│   │   └── schema.prisma          # PostgreSQL database schema
│   ├── public/
│   └── src/
│       ├── actions/              # User registration
│       ├── app/                  # Pages and REST API routes
│       ├── components/           # Upload and analysis interface
│       ├── lib/                  # API quota management
│       ├── schemas/              # Input validation
│       ├── server/               # Authentication and database access
│       ├── styles/
│       └── env.js                # Environment variable validation
├── .gitignore
└── README.md
```

## Installation and Configuration

The machine learning and web application components use separate dependency files and environment configurations. AWS resources are not provisioned merely by cloning the repository or installing its dependencies.

### Prerequisites

- Python 3.11 and pip
- Node.js and npm compatible with the project's Next.js version
- A PostgreSQL database
- An AWS account and configured AWS credentials
- Amazon S3 storage and appropriate SageMaker IAM roles
- MELD dataset for training, or an existing compatible trained model artifact for inference
- AWS GPU instance quota and availability for SageMaker training and deployment

### 1. Clone the Repository

```bash
git clone https://github.com/haszee/AI-video-sentiment-model.git
cd AI-video-sentiment-model
```

The Python launcher scripts resolve their source directories and `.env` file relative to their own locations. They can therefore be launched from the repository root without moving any project files.

### 2. Configure the Machine Learning Component

From the repository root:

```bash
python -m venv video-sentiment-model-training/.venv
```

Activate the environment on macOS or Linux:

```bash
source video-sentiment-model-training/.venv/bin/activate
```

On Windows PowerShell:

```powershell
.\video-sentiment-model-training\.venv\Scripts\Activate.ps1
```

Install the launcher dependencies:

```bash
python -m pip install -r video-sentiment-model-training/requirements.txt
```

Copy `video-sentiment-model-training/.env.example` to `video-sentiment-model-training/.env` and configure the following variables:

```dotenv
AWS_DEFAULT_REGION=us-east-1

SAGEMAKER_TRAINING_ROLE_ARN=arn:aws:iam::ACCOUNT_ID:role/TrainingRole
SAGEMAKER_DEPLOYMENT_ROLE_ARN=arn:aws:iam::ACCOUNT_ID:role/DeploymentRole

SAGEMAKER_DATASET_S3_URI=s3://YOUR_BUCKET/dataset
SAGEMAKER_TENSORBOARD_S3_URI=s3://YOUR_BUCKET/tensorboard
SAGEMAKER_MODEL_S3_URI=s3://YOUR_BUCKET/PATH/model.tar.gz

SAGEMAKER_ENDPOINT_NAME=sentiment-analysis-endpoint
```

| Variable | Purpose |
| --- | --- |
| `AWS_DEFAULT_REGION` | Region used by the Python AWS SDK |
| `SAGEMAKER_TRAINING_ROLE_ARN` | Execution role for the training job |
| `SAGEMAKER_DEPLOYMENT_ROLE_ARN` | Execution role for model hosting |
| `SAGEMAKER_DATASET_S3_URI` | S3 prefix containing the MELD splits |
| `SAGEMAKER_TENSORBOARD_S3_URI` | S3 destination for TensorBoard logs |
| `SAGEMAKER_MODEL_S3_URI` | S3 URI of the trained model archive |
| `SAGEMAKER_ENDPOINT_NAME` | Name of the inference endpoint |

Use an AWS CLI profile, IAM Identity Center, or other supported AWS credential provider for the Python launchers. Do not commit actual credentials or populated `.env` files.

### 3. Prepare the MELD Dataset and Train the Model

Download the MELD dataset and upload its extracted files to the S3 prefix configured in `SAGEMAKER_DATASET_S3_URI`. The training script expects the following structure:

```text
dataset/
├── train/
│   ├── train_sent_emo.csv
│   └── train_splits/
├── dev/
│   ├── dev_sent_emo.csv
│   └── dev_splits_complete/
└── test/
    ├── test_sent_emo.csv
    └── output_repeated_splits_test/
```

Launch training from the repository root:

```bash
python video-sentiment-model-training/train_sagemaker.py
```

SageMaker installs the training container dependencies, runs `training/train.py`, and saves the model artifact to S3. After the training job completes, obtain its model artifact URI from the SageMaker console and set `SAGEMAKER_MODEL_S3_URI` to that location.

If a compatible trained checkpoint is already available, skip the training job and configure the URI of its SageMaker-compatible model archive directly.

### 4. Deploy the Model

The SageMaker model archive should contain the trained `model.pth` checkpoint at its root (the inference handler also supports a nested `model/model.pth` path). The deployment script supplies the inference source directory and its dependencies to SageMaker.

From the repository root, run:

```bash
python video-sentiment-model-training/deployment/deploy_endpoint.py
```

The script is configured to provision a real-time SageMaker endpoint on one `ml.g5.xlarge` instance. Verify that the selected region supports the requested PyTorch container and instance type, and that the endpoint can retrieve the model artifact, pretrained dependencies, and uploaded videos.

### 5. Configure the Web Application

From the repository root:

```bash
cd web-app
npm ci
```

Copy `web-app/.env.example` to `web-app/.env` and supply the required values:

```dotenv
DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/DATABASE"
AUTH_SECRET="your-generated-auth-secret"

AWS_REGION="us-east-1"
AWS_ACCESS_KEY_ID="your-access-key-id"
AWS_SECRET_ACCESS_KEY="your-secret-access-key"
AWS_INFERENCE_BUCKET="your-video-upload-bucket"
AWS_ENDPOINT_NAME="sentiment-analysis-endpoint"
```

Use the connection string supplied by your PostgreSQL provider. Generate a strong, random authentication secret, and store AWS credentials securely. The application currently expects the access key variables shown above; using role-based or temporary credentials may require changes to its credential configuration.

The values of `AWS_REGION` and `AWS_ENDPOINT_NAME` must match the region and endpoint name used by the Python deployment script. The inference bucket must be accessible to the SageMaker execution role.

Initialize the PostgreSQL schema for a fresh development database:

```bash
npx prisma generate
npx prisma db push
```

Start the development server:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), register an account, and upload a short video to test the configured endpoint.

For production, create and maintain Prisma migrations instead of relying on `db push` as a deployment migration strategy.

### 6. Configure S3 and IAM

Keep the S3 bucket private and configure CORS to allow direct browser uploads from the web application's origins. For example:

```json
[
  {
    "AllowedHeaders": ["*"],
    "AllowedMethods": ["PUT"],
    "AllowedOrigins": [
      "http://localhost:3000",
      "https://your-app.example.com"
    ],
    "ExposeHeaders": ["ETag"],
    "MaxAgeSeconds": 3000
  }
]
```

Replace the example production origin with the actual application domain.

Use least-privilege AWS permissions. The training role needs to read dataset files and write training artifacts and logs. The inference role needs access to the model artifact and uploaded videos. The web application needs permission to sign S3 uploads and invoke the configured SageMaker endpoint. The identity launching the training and deployment jobs also needs the appropriate SageMaker permissions and permission to pass the execution roles.

### 7. Web Application Deployment

The web application can be deployed independently of the machine learning component to a compatible Next.js hosting provider, such as Vercel. For Vercel, use the following monorepo settings:

| Setting | Value |
| --- | --- |
| Root directory | `web-app` |
| Framework | Next.js |
| Install command | `npm ci` |
| Build command | `npm run build` |
| Output directory | Next.js default |

Configure the production environment variables and PostgreSQL database through the hosting platform. No root-level `package.json` or monorepo build tool is required.

Before publishing, update dependencies to supported, security-patched versions, initialize the production database, verify authentication and API permissions, and test the complete workflow with a short MP4 video. Real-time inference and the web host's request duration limits must be compatible with the processing time.

> **AWS cost note:** Training and GPU inference instances may incur charges. A provisioned real-time endpoint can continue to incur charges while idle. Delete unused SageMaker endpoints and review S3 storage and lifecycle policies when testing is complete.

## Limitations and Future Improvements

- The model is trained on a scripted conversational dataset, and its performance may not generalize to other settings or populations. Emotion predictions are model classifications, not verified internal emotional states.
- The current visual encoder processes the first 30 frames of each segment. Speech transcription errors and poor audio or video quality may affect predictions.
- The audio CNN convolutional weights are frozen despite being randomly initialized. Training or replacing this feature extractor is a potential model improvement that requires retraining.
- The existing pipeline uses synchronous real-time inference. Asynchronous inference and a job-status mechanism would better support long videos.
- Production hardening should include upload size and duration limits, safe temporary file isolation and cleanup, reliable quota accounting under concurrency, and secure retention of uploaded videos.
- FFmpeg is installed dynamically in the training and inference environments. A prebuilt container would improve reproducibility and remove startup-time installation dependencies.
- Additional evaluation, automated tests, CI/CD, dependency security updates, and inference benchmarking would improve deployment readiness.

## License and Acknowledgements

The machine learning and web application directories include MIT license files: [machine learning license](video-sentiment-model-training/LICENSE.MD) and [web application license](web-app/LICENSE.MD). The MELD dataset is distributed separately under its applicable terms.

This project uses MELD, PyTorch, Hugging Face Transformers, OpenAI Whisper, AWS SageMaker, and Next.js. See the [MELD project website](https://affective-meld.github.io/) and the included [dataset README](video-sentiment-model-training/dataset/README.txt) for dataset attribution and citation information.
