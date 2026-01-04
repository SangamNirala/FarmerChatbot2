// Chat functionality
const chatMessages = document.getElementById('chatMessages');
const userInput = document.getElementById('userInput');
const sendButton = document.getElementById('sendButton');

// Handle Enter key press
userInput.addEventListener('keypress', function(e) {
    if (e.key === 'Enter') {
        sendMessage();
    }
});

function setExample(text) {
    userInput.value = text;
    userInput.focus();
}

function addMessage(content, isUser = false, metadata = {}) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    
    if (isUser) {
        contentDiv.innerHTML = `<strong>You:</strong> ${escapeHtml(content)}`;
    } else {
        contentDiv.innerHTML = `<strong>Bot:</strong> ${formatBotMessage(content)}`;
        
        // Add metadata if available
        if (metadata.intent || metadata.confidence) {
            const metaDiv = document.createElement('div');
            metaDiv.className = 'message-meta';
            let metaText = [];
            if (metadata.intent) metaText.push(`Intent: ${metadata.intent}`);
            if (metadata.confidence) metaText.push(`Confidence: ${(metadata.confidence * 100).toFixed(0)}%`);
            metaDiv.textContent = metaText.join(' | ');
            contentDiv.appendChild(metaDiv);
        }
    }
    
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    
    // Scroll to bottom
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addLoadingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot-message';
    messageDiv.id = 'loadingMessage';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.innerHTML = '<strong>Bot:</strong> <span class="loading"></span> Thinking...';
    
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeLoadingMessage() {
    const loadingMsg = document.getElementById('loadingMessage');
    if (loadingMsg) {
        loadingMsg.remove();
    }
}

async function sendMessage() {
    const message = userInput.value.trim();
    
    if (!message) {
        return;
    }
    
    // Add user message to chat
    addMessage(message, true);
    
    // Clear input
    userInput.value = '';
    
    // Disable send button
    sendButton.disabled = true;
    
    // Show loading message
    addLoadingMessage();
    
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ message: message })
        });
        
        const data = await response.json();
        
        // Remove loading message
        removeLoadingMessage();
        
        if (data.success) {
            addMessage(data.answer, false, {
                intent: data.intent,
                confidence: data.confidence
            });
        } else {
            addMessage(`Error: ${data.error}`, false);
        }
        
    } catch (error) {
        removeLoadingMessage();
        addMessage(`Connection error: ${error.message}. Please ensure the backend is running.`, false);
    } finally {
        // Re-enable send button
        sendButton.disabled = false;
        userInput.focus();
    }
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatBotMessage(text) {
    // Convert markdown-style formatting to HTML
    text = escapeHtml(text);
    
    // Bold text
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    // Line breaks
    text = text.replace(/\n/g, '<br>');
    
    // Numbered lists
    text = text.replace(/(\d+\.\s)/g, '<br>$1');
    
    // Bullet points
    text = text.replace(/•/g, '<br>•');
    
    return text;
}

// Check backend health on load
window.addEventListener('load', async function() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        if (data.backend !== 'healthy') {
            addMessage('⚠️ Warning: Backend is not responding. Please start the backend server.', false);
        }
    } catch (error) {
        addMessage('⚠️ Warning: Cannot connect to backend. Please ensure the backend is running on port 8002.', false);
    }
});
