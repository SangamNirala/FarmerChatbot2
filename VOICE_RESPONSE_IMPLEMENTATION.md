# Voice Response Endpoint Implementation

## Overview

The voice response endpoint enables the Agriculture Chatbot to generate audio responses for text answers, completing the voice interaction loop. This feature allows farmers to receive spoken responses in their native language, improving accessibility and usability.

## Implementation Details

### Endpoint: GET /query/voice/response/{query_id}

**Purpose**: Generate and return an audio file for a text response from a previous query.

**Parameters**:
- `query_id` (path): Session ID from a previous query
- `language` (query, optional): Language code for TTS (defaults to session language)
- `output_format` (query, optional): Output format - 'file', 'base64', or 'both' (default: 'both')
- `slow` (query, optional): Whether to use slow speech speed (default: false)

**Response**:
```json
{
  "success": true,
  "query_id": "550e8400-e29b-41d4-a716-446655440000",
  "audio_url": "/audio/550e8400-e29b-41d4-a716-446655440000_en.mp3",
  "audio_base64": "//uQxAAAAAAAAAAAAAAASW5mbw...",
  "language": "en",
  "duration_estimate": 15.5,
  "cached": false
}
```

### Endpoint: GET /audio/{filename}

**Purpose**: Serve cached audio files.

**Parameters**:
- `filename` (path): Name of the audio file (e.g., "query_id_en.mp3")

**Response**: Audio file (audio/mpeg)

## Features

### 1. Language Selection

The endpoint supports multiple languages for text-to-speech:
- English (en)
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Marathi (mr)
- Bengali (bn)
- Gujarati (gu)
- Kannada (kn)
- Malayalam (ml)
- Punjabi (pa)
- Urdu (ur)

Language selection priority:
1. Explicit `language` parameter
2. Session preferred language (from original query)
3. Default to English

### 2. Audio Caching

Generated audio files are cached in memory to improve performance:
- Cache key: `{query_id}_{language}_{slow}`
- Cached files are served instantly on subsequent requests
- Cache includes file path, duration estimate, and language
- Files are stored in the configured TTS output directory

### 3. Multiple Output Formats

**File Format** (`output_format=file`):
- Returns audio URL: `/audio/{filename}`
- File can be downloaded or streamed
- Suitable for web applications

**Base64 Format** (`output_format=base64`):
- Returns base64 encoded audio string
- Suitable for embedding in JSON responses
- Useful for mobile apps and APIs

**Both Formats** (`output_format=both`):
- Returns both audio URL and base64 encoded audio
- Maximum flexibility for clients

### 4. Speech Speed Control

The `slow` parameter enables slower speech for:
- Learning and educational purposes
- Accessibility for hearing-impaired users
- Better comprehension for complex agricultural terms

## Configuration

### Environment Variables

```bash
# Enable/disable text-to-speech
TEXT_TO_SPEECH_ENABLED=true

# Directory to save generated audio files
TTS_OUTPUT_DIR=./data/audio_output

# Use slow speech speed by default
TTS_SLOW_SPEECH=false
```

### Initialization

Text-to-speech is initialized during application startup:

```python
# Initialize text-to-speech
text_to_speech_enabled = config.get_bool('TEXT_TO_SPEECH_ENABLED', default=True)
tts_output_dir = config.get('TTS_OUTPUT_DIR', default='./audio_cache')
text_to_speech = create_text_to_speech(
    enabled=text_to_speech_enabled,
    output_dir=tts_output_dir
)
```

## Usage Examples

### Example 1: Generate Voice Response in English

```bash
# Submit a query
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the symptoms of citrus canker?"}'

# Response includes session_id
# {
#   "success": true,
#   "session_id": "abc123",
#   "intent": "disease",
#   "answer": "Citrus canker is a bacterial disease..."
# }

# Generate voice response
curl http://localhost:8002/query/voice/response/abc123?output_format=file

# Response
# {
#   "success": true,
#   "query_id": "abc123",
#   "audio_url": "/audio/abc123_en.mp3",
#   "language": "en",
#   "duration_estimate": 12.5,
#   "cached": false
# }

# Download audio file
curl http://localhost:8002/audio/abc123_en.mp3 -o response.mp3
```

### Example 2: Generate Voice Response in Hindi

```bash
# Generate Hindi audio for the same query
curl http://localhost:8002/query/voice/response/abc123?language=hi&output_format=both

# Response includes both URL and base64
# {
#   "success": true,
#   "query_id": "abc123",
#   "audio_url": "/audio/abc123_hi.mp3",
#   "audio_base64": "//uQxAAAAAAAAAAAAAAASW5mbw...",
#   "language": "hi",
#   "duration_estimate": 14.2,
#   "cached": false
# }
```

### Example 3: Use Base64 Audio in Mobile App

```python
import requests
import base64

# Get voice response with base64 encoding
response = requests.get(
    "http://localhost:8002/query/voice/response/abc123",
    params={"output_format": "base64", "language": "hi"}
)

data = response.json()
audio_base64 = data["audio_base64"]

# Decode and save audio
audio_bytes = base64.b64decode(audio_base64)
with open("response.mp3", "wb") as f:
    f.write(audio_bytes)

# Or send to mobile app via API
```

### Example 4: Slow Speech for Learning

```bash
# Generate slow speech for educational purposes
curl http://localhost:8002/query/voice/response/abc123?slow=true&output_format=file

# Response
# {
#   "success": true,
#   "query_id": "abc123",
#   "audio_url": "/audio/abc123_en_true.mp3",
#   "language": "en",
#   "duration_estimate": 25.0,  # Longer duration for slow speech
#   "cached": false
# }
```

## Integration with Voice Query Endpoint

The voice response endpoint completes the voice interaction loop:

1. **Voice Input** → POST /query/voice
   - Farmer speaks query in native language
   - Audio is transcribed to text
   - Query is processed normally

2. **Text Processing** → Query Router
   - Intent classification
   - Information retrieval
   - Response generation

3. **Voice Output** → GET /query/voice/response/{query_id}
   - Text response is converted to speech
   - Audio is returned in farmer's language
   - Complete voice-to-voice interaction

## Use Cases

### 1. Low Literacy Support
Farmers with limited reading ability can:
- Speak their questions
- Listen to responses
- No text interaction required

### 2. Accessibility
Visually impaired users can:
- Use screen readers with voice input
- Receive audio responses
- Full accessibility support

### 3. Mobile Applications
Mobile apps can:
- Record farmer's voice query
- Submit to /query/voice endpoint
- Get audio response
- Play audio to farmer

### 4. Messaging Platform Integration
WhatsApp/Telegram bots can:
- Receive voice messages from farmers
- Process queries
- Send voice message responses
- Natural conversation flow

### 5. Multilingual Support
Farmers can:
- Ask questions in their native language
- Receive responses in the same language
- Audio in regional languages (Hindi, Tamil, Telugu, etc.)

## Performance Considerations

### Caching Strategy
- Audio files are cached after first generation
- Cache key includes query_id, language, and speed
- Subsequent requests are served instantly from cache
- Reduces TTS API calls and improves response time

### File Storage
- Audio files are stored in configured output directory
- Files persist across application restarts
- Consider implementing cleanup for old files
- Monitor disk space usage

### Response Time
- First request: 2-5 seconds (TTS generation)
- Cached requests: < 100ms (file serving)
- Base64 encoding adds minimal overhead

## Error Handling

### Service Unavailable (503)
```json
{
  "detail": "Text-to-speech service is not available"
}
```
Occurs when:
- TTS is disabled in configuration
- TTS service fails to initialize

### Not Found (404)
```json
{
  "detail": "Query/session abc123 not found or expired"
}
```
Occurs when:
- Invalid session ID
- Session has expired
- No response text available

### Internal Server Error (500)
```json
{
  "detail": "Failed to generate audio: ..."
}
```
Occurs when:
- TTS generation fails
- File system errors
- Unexpected exceptions

## Testing

### Unit Tests
Run unit tests with:
```bash
python -m pytest test_voice_response_endpoint.py -v
```

### Integration Tests
Run integration tests with server running:
```bash
# Start server
python main.py

# In another terminal
python test_voice_response_integration.py
```

### Demo Script
Run demo to see feature in action:
```bash
# Start server
python main.py

# In another terminal
python demo_voice_response.py
```

## Future Enhancements

### 1. Audio Format Options
- Support multiple audio formats (MP3, WAV, OGG)
- Configurable audio quality/bitrate
- Streaming audio responses

### 2. Voice Customization
- Male/female voice selection
- Voice speed adjustment
- Pitch and tone control

### 3. Advanced Caching
- Redis-based distributed cache
- TTL-based cache expiration
- Cache size limits and cleanup

### 4. Audio Processing
- Noise reduction
- Volume normalization
- Audio compression

### 5. Analytics
- Track audio generation requests
- Monitor cache hit rates
- Analyze language preferences

## Conclusion

The voice response endpoint completes the voice interaction loop for the Agriculture Chatbot, enabling:
- Full voice-to-voice interaction
- Multilingual audio responses
- Improved accessibility
- Better user experience for farmers

This feature is essential for reaching farmers with low literacy and providing accessible agricultural information through voice interfaces.
