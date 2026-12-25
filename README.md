
# 🎬 VideoMind AI
### Multimodal Video Understanding & Question Answering System

VideoMind AI is an AI-powered video question-answering application that allows users to upload videos and interact with their content through natural language queries.

The application combines **Speech Recognition, Computer Vision, Embeddings, Vector Search, and Retrieval-Augmented Generation (RAG)** to extract meaningful information from video content and generate context-aware answers.

Instead of manually watching an entire video to find specific information, users can simply upload it and ask questions.

---

## ✨ Key Features

- **Video Upload:** Upload videos in MP4, AVI, MOV, and MKV formats.
- **Speech Recognition:** Extract spoken content using OpenAI Whisper.
- **Visual Understanding:** Generate image captions from sampled video frames using BLIP.
- **Timestamp-Aware Retrieval:** Associate extracted information with video timestamps.
- **Semantic Search:** Retrieve relevant information using MiniLM embeddings and FAISS.
- **RAG-Based Question Answering:** Generate answers grounded in retrieved video context.
- **Interactive Chat Interface:** Ask multiple questions about the uploaded video through Streamlit.
- **Cloud LLM Integration:** Use Groq for fast language model inference.

---

## 🧠 System Architecture

VideoMind AI follows a multimodal RAG architecture in which audio and visual information are independently extracted and converted into text before being combined into a searchable knowledge base.

```text
                 User Video Upload
                         |
                  Video Processing
                         |
             +-----------+-----------+
             |                       |
        Audio Extraction        Frame Extraction
             |                       |
          Whisper                   OpenCV
             |                       |
      Speech Transcription      Sampled Frames
             |                       |
             |                      BLIP
             |                       |
             |                 Image Captions
             |                       |
             +-----------+-----------+
                         |
                Timestamped Documents
                         |
                  Text Chunking
                         |
                MiniLM Embeddings
                         |
                  FAISS Vector DB
                         |
                  User Question
                         |
                Similarity Search
                         |
                Retrieved Context
                         |
                    Groq LLM
                         |
                  AI-Generated Answer
```

---

## ⚙️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| Streamlit | Interactive frontend |
| OpenAI Whisper | Audio transcription |
| OpenCV | Video processing and frame extraction |
| BLIP | Image caption generation |
| Hugging Face Transformers | Vision model integration |
| Sentence Transformers | Text embeddings |
| MiniLM | Semantic representation |
| LangChain | RAG pipeline and document processing |
| FAISS | Vector database and similarity search |
| Groq | Cloud-based LLM inference |
| LlamaIndex / LangGraph | Not currently used |

---

## 🔄 How It Works

### 1. Video Ingestion
Users upload their videos through the Streamlit interface. The application temporarily stores the uploaded file for processing.

### 2. Audio Processing
Whisper processes the video's audio and generates text transcriptions along with start and end timestamps.

### 3. Visual Processing
OpenCV extracts video frames at approximately 10-second intervals. BLIP analyzes the sampled frames and generates natural-language captions describing their visual content.

### 4. Document Creation
Speech transcriptions and visual captions are converted into LangChain documents. Each document contains metadata identifying its timestamp and whether the information originated from spoken or visual content.

### 5. Text Chunking and Embeddings
The extracted information is divided into manageable chunks using `RecursiveCharacterTextSplitter`.

The Sentence Transformers MiniLM model converts these chunks into numerical vector embeddings.

### 6. Vector Storage and Retrieval
FAISS stores the embeddings and performs semantic similarity search to identify the most relevant video information based on the user's question.

### 7. Answer Generation
The retrieved context is passed to a Groq-hosted language model, which generates a natural-language response grounded in the extracted video information.

---

## 📁 Project Structure

```text
VideoMind-AI/
│
├── app.py
│
├── requirements.txt
│
├── .env.example
│
│
└── README.md
```

---

## 🚀 Installation and Setup

Follow these steps to run VideoMind AI locally.

### Prerequisites

- Python 3.10 or compatible version supported by the dependencies.
- FFmpeg installed and available in system PATH.
- Groq API key.
- Internet connection for downloading pretrained models and accessing Groq.

### 1. Clone the Repository

```bash
git clone https://github.com/sanyamjain-2006/chat-with-your-videos.git

cd VideoMind-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install FFmpeg

Whisper requires FFmpeg for audio processing.

On Windows:

```bash
winget install Gyan.FFmpeg
```

Verify installation:

```bash
ffmpeg -version
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/

**Important:** Never upload your actual `.env` file or API key to GitHub.

### 6. Launch the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, usually:

```text
http://localhost:8501
```

Upload a video and start asking questions!

---

## 🔐 Processing Architecture

VideoMind AI currently follows a hybrid local-cloud architecture.

| Component | Processing Location |
|---|---|
| Whisper | Local |
| BLIP | Local |
| MiniLM Embeddings | Local |
| FAISS Vector Search | Local |
| Groq LLM | Cloud |

The pretrained models are downloaded and executed locally, while the retrieved textual context is sent to Groq for answer generation.

---

## ⚠️ Current Limitations

- Visual analysis samples approximately one frame every 10 seconds, so short events may not be detected.
- BLIP generates image captions rather than performing comprehensive video action recognition.
- Local model inference requires sufficient RAM, storage, and processing resources.
- FAISS storage is currently session-based and is not persistent across server restarts.
- Answer quality depends on the information successfully extracted and retrieved from the video.
- Processing time increases with video duration and resolution.

---

## 🔮 Future Enhancements

- Scene detection for more intelligent frame extraction.
- Persistent vector database integration.
- Advanced vision-language models for deeper visual understanding.
- Cloud-based audio and visual processing.
- Clickable timestamps for direct video navigation.
- Support for multiple video uploads.
- Improved conversational memory and retrieval.
- Optimized processing for resource-constrained devices.

---

## 🔒 Privacy

Uploaded videos are processed by the machine hosting the application. Retrieved transcripts and visual captions are sent to Groq for LLM-based answer generation.

Avoid uploading confidential or sensitive videos unless you are comfortable with this processing arrangement and the relevant service policies.

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

If you encounter a bug or have an idea for a new feature, feel free to open an issue or submit a pull request.

---

## 👨‍💻 Author
Sanyam Jain
**Developed as an AI/ML learning project.**

Exploring the integration of Multimodal AI, Computer Vision, Speech Recognition, Semantic Search, and Retrieval-Augmented Generation.

---

⭐ If you find this project interesting, consider giving the repository a star!
