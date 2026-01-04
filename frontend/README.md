# Agriculture Chatbot - Flask Frontend

Simple chatbot interface for the Agriculture RAG system.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure the backend is running on port 8002:
```bash
cd ..
python main.py
```

3. Run the Flask frontend:
```bash
python app.py
```

4. Open your browser and go to:
```
http://localhost:5000
```

## Configuration

You can configure the backend URL and frontend port using environment variables:

```bash
# Backend API URL (default: http://localhost:8002)
export BACKEND_URL=http://localhost:8002

# Frontend port (default: 5000)
export FRONTEND_PORT=5000
```

## Features

- Simple and clean chat interface
- Real-time communication with backend API
- Example questions for quick testing
- Intent and confidence display
- Error handling and connection status
- Responsive design

## Usage

1. Type your question in the input box
2. Click "Send" or press Enter
3. View the bot's response with intent classification and confidence score
4. Use example buttons for quick testing

## Example Questions

- "What is citrus canker?"
- "What government schemes are available for farmers?"
- "How to treat HLB disease?"
- "Tell me about PM-KISAN scheme"
